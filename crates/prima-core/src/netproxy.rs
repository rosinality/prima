//! The sandbox's one way to the network: an HTTP proxy in prima's own process, for the hosts the person lists in
//! `~/.prima/config.toml` (`[sandbox] allow_hosts`), and nothing else. Commands inside the sandbox get
//! `HTTP_PROXY`/`HTTPS_PROXY` pointing at it; the sandbox lets them reach the proxy and no other address.
//!
//! - macOS: the proxy listens on 127.0.0.1 at a port of its own, the only one the sandbox profile lets out.
//! - Linux: the sandbox has a network of its own, without the host's loopback, and may not open new Unix sockets.
//!   prima's init inside it listens on the sandbox's loopback and hands each connection over an inherited socket
//!   pair (`PROXY_FD`) to prima outside, which serves it here.
//!
//! What the proxy takes: `CONNECT host:port` (HTTPS) and plain HTTP requests with an absolute URL, to a host listed
//! exactly or under a listed `*.domain`, on port 80 or 443. It refuses IP addresses, resolves the name itself and
//! refuses one that leads to the host's own or a private network, then connects to the address it checked (a second
//! lookup cannot change it).

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Where the sandbox's init hands connections to prima (Linux).
pub const PROXY_FD: i32 = 14;
/// The port the proxy is reached at inside a Linux sandbox (its own loopback).
pub const LINUX_PORT: u16 = 3128;

pub type Resolve = Arc<dyn Fn(&str, u16) -> std::pin::Pin<Box<dyn std::future::Future<Output = Vec<SocketAddr>> + Send>> + Send + Sync>;

pub struct Rules {
    pub hosts: Vec<String>,
    pub ports: Vec<u16>,
    /// Only for tests: let names resolve to the host's own or private addresses.
    pub permit_private: bool,
    pub resolve: Resolve,
}

impl Rules {
    /// The person's list, as the proxy takes it: ports 80 and 443, names resolved by the system.
    pub fn new(hosts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            hosts: hosts.iter().map(|h| h.trim().to_lowercase()).filter(|h| !h.is_empty()).collect(),
            ports: vec![80, 443],
            permit_private: false,
            resolve: Arc::new(|host: &str, port: u16| {
                let host = host.to_string();
                Box::pin(async move { tokio::net::lookup_host((host.as_str(), port)).await.map(|a| a.collect()).unwrap_or_default() })
            }),
        })
    }

    /// Why *host* is not let through, if it is not.
    pub fn refuse(&self, host: &str, port: u16) -> Option<String> {
        let host = host.trim_end_matches('.').to_lowercase();
        if host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok() {
            return Some(format!("{host} is an address, not a name; only listed host names are reached"));
        }
        if !self.ports.contains(&port) {
            return Some(format!("port {port} is not let through (only 80 and 443)"));
        }
        let listed = self.hosts.iter().any(|h| match h.strip_prefix("*.") {
            Some(domain) => host == domain || host.ends_with(&format!(".{domain}")),
            None => host == *h,
        });
        (!listed).then(|| format!("{host} is not in the sandbox's allow_hosts (~/.prima/config.toml)"))
    }
}

/// Whether *ip* is on the public internet: not this host, a private network, a link or a multicast group.
pub fn public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            !(v4.is_loopback() || v4.is_private() || v4.is_link_local() || v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast()
                || v4.octets()[0] == 100 && (64..128).contains(&v4.octets()[1]) // carrier-grade NAT
                || v4.octets()[0] == 0)
        }
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => public(IpAddr::V4(v4)),
            None => {
                let seg = v6.segments()[0];
                !(v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() || (seg & 0xfe00) == 0xfc00 || (seg & 0xffc0) == 0xfe80)
            }
        },
    }
}

/// The address to connect to for *host*: resolved here, and every answer public (unless the rules say otherwise).
async fn reach(rules: &Rules, host: &str, port: u16) -> Result<SocketAddr> {
    if let Some(why) = rules.refuse(host, port) {
        bail!("{why}");
    }
    let addrs = (rules.resolve)(host, port).await;
    if addrs.is_empty() {
        bail!("{host} does not resolve");
    }
    if !rules.permit_private && addrs.iter().any(|a| !public(a.ip())) {
        bail!("{host} leads to this machine or a private network, which the sandbox does not reach");
    }
    Ok(addrs[0])
}

/// Serve one connection from inside the sandbox: a CONNECT tunnel or one plain HTTP request.
pub async fn serve(rules: Arc<Rules>, mut client: TcpStream) {
    if let Err(e) = serve_inner(&rules, &mut client).await {
        let body = format!("prima: {e:#}\n");
        let _ = client
            .write_all(format!("HTTP/1.1 403 Forbidden\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).as_bytes())
            .await;
    }
}

async fn serve_inner(rules: &Rules, client: &mut TcpStream) -> Result<()> {
    // The request head, at most 16 KiB.
    let mut head = Vec::new();
    let mut buf = [0u8; 4096];
    let end = loop {
        let n = client.read(&mut buf).await?;
        if n == 0 {
            bail!("the request ended early");
        }
        head.extend_from_slice(&buf[..n]);
        if let Some(i) = head.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if head.len() > 16 << 10 {
            bail!("the request head is too long");
        }
    };
    let text = String::from_utf8_lossy(&head[..end]).to_string();
    let first = text.lines().next().unwrap_or_default();
    let mut parts = first.split_whitespace();
    let (method, target) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
    if method.eq_ignore_ascii_case("CONNECT") {
        let (host, port) = split_host_port(target, 443)?;
        let addr = reach(rules, &host, port).await?;
        let mut upstream = TcpStream::connect(addr).await.map_err(|e| anyhow!("could not reach {host}: {e}"))?;
        client.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n").await?;
        // Bytes that came after the head belong to the tunnel.
        upstream.write_all(&head[end..]).await?;
        let _ = tokio::io::copy_bidirectional(client, &mut upstream).await;
        return Ok(());
    }
    // Plain HTTP: `GET http://host[:port]/path HTTP/1.1`, sent on as `GET /path` with the connection closed after.
    let rest = target.strip_prefix("http://").ok_or_else(|| anyhow!("only CONNECT and http:// requests go through the proxy"))?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = split_host_port(authority, 80)?;
    let addr = reach(rules, &host, port).await?;
    let mut upstream = TcpStream::connect(addr).await.map_err(|e| anyhow!("could not reach {host}: {e}"))?;
    let version = parts.next().unwrap_or("HTTP/1.1");
    let mut out = format!("{method} {path} {version}\r\n");
    for line in text.lines().skip(1).filter(|l| !l.is_empty()) {
        let name = line.split(':').next().unwrap_or_default().trim().to_lowercase();
        if !["proxy-connection", "proxy-authorization", "connection", "keep-alive"].contains(&name.as_str()) {
            out.push_str(line);
            out.push_str("\r\n");
        }
    }
    out.push_str("connection: close\r\n\r\n");
    upstream.write_all(out.as_bytes()).await?;
    upstream.write_all(&head[end..]).await?;
    let _ = tokio::io::copy_bidirectional(client, &mut upstream).await;
    Ok(())
}

fn split_host_port(authority: &str, default: u16) -> Result<(String, u16)> {
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.ends_with(']') || h.starts_with('[') => (h, p.parse::<u16>().map_err(|_| anyhow!("bad port in {authority}"))?),
        _ => (authority, default),
    };
    if host.is_empty() {
        bail!("no host in {authority}");
    }
    Ok((host.to_string(), port))
}

/// A proxy listening on 127.0.0.1 (macOS), served on the current runtime: its port.
pub fn listen(rules: Arc<Rules>) -> Result<u16> {
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    std_listener.set_nonblocking(true)?;
    let port = std_listener.local_addr()?.port();
    let rt = tokio::runtime::Handle::try_current()?;
    rt.spawn(async move {
        let Ok(listener) = tokio::net::TcpListener::from_std(std_listener) else { return };
        while let Ok((conn, _)) = listener.accept().await {
            tokio::spawn(serve(rules.clone(), conn));
        }
    });
    Ok(port)
}

/// Linux: serve the connections the sandbox's init hands over *pair*, until it closes.
pub fn serve_handed(rules: Arc<Rules>, pair: std::os::unix::net::UnixStream) {
    let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
    // Receiving descriptors blocks: a thread of its own, each connection served on the runtime.
    std::thread::spawn(move || {
        while let Some(fd) = receive_fd(&pair) {
            // SAFETY: a descriptor just received with SCM_RIGHTS, owned here from now on.
            let std_stream = unsafe { <std::net::TcpStream as std::os::fd::FromRawFd>::from_raw_fd(fd) };
            let rules = rules.clone();
            rt.spawn(async move {
                if std_stream.set_nonblocking(true).is_ok()
                    && let Ok(s) = TcpStream::from_std(std_stream)
                {
                    serve(rules, s).await;
                }
            });
        }
    });
}

/// One descriptor sent with SCM_RIGHTS over *sock* (a message without one is passed over); `None` when it closes.
pub fn receive_fd(sock: &std::os::unix::net::UnixStream) -> Option<i32> {
    use std::os::fd::AsRawFd;
    loop {
        let mut byte = [0u8; 1];
        let mut iov = libc::iovec { iov_base: byte.as_mut_ptr().cast(), iov_len: 1 };
        let mut cmsg = [0u8; 64];
        // SAFETY: a zeroed msghdr pointing at our buffers; recvmsg fills them.
        unsafe {
            let mut msg: libc::msghdr = std::mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cmsg.as_mut_ptr().cast();
            msg.msg_controllen = cmsg.len() as _;
            if libc::recvmsg(sock.as_raw_fd(), &mut msg, 0) <= 0 {
                return None;
            }
            let c = libc::CMSG_FIRSTHDR(&msg);
            if !c.is_null() && (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                return Some(std::ptr::read_unaligned(libc::CMSG_DATA(c) as *const i32));
            }
        }
    }
}

/// Send descriptor *fd* with SCM_RIGHTS over *sock* (the sandbox's init).
pub fn send_fd(sock: i32, fd: i32) -> bool {
    let mut byte = [0u8; 1];
    let mut iov = libc::iovec { iov_base: byte.as_mut_ptr().cast(), iov_len: 1 };
    // SAFETY: CMSG_SPACE for one int; the buffer outlives the call.
    unsafe {
        let space = libc::CMSG_SPACE(std::mem::size_of::<i32>() as u32) as usize;
        let mut cmsg = vec![0u8; space];
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cmsg.as_mut_ptr().cast();
        msg.msg_controllen = space as _;
        let c = libc::CMSG_FIRSTHDR(&msg);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<i32>() as u32) as _;
        std::ptr::write_unaligned(libc::CMSG_DATA(c) as *mut i32, fd);
        libc::sendmsg(sock, &msg, 0) > 0
    }
}

/// The sandbox's init (Linux): listen on the sandbox's loopback at *port* and hand each connection to prima.
pub fn hand_over(sock: i32, port: u16) {
    std::thread::spawn(move || {
        let Ok(listener) = std::net::TcpListener::bind(("127.0.0.1", port)) else { return };
        for conn in listener.incoming().flatten() {
            use std::os::fd::AsRawFd;
            if !send_fd(sock, conn.as_raw_fd()) {
                return;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules(hosts: &[&str]) -> Rules {
        let r = Rules::new(&hosts.iter().map(|h| h.to_string()).collect::<Vec<_>>());
        Arc::try_unwrap(r).ok().unwrap()
    }

    #[test]
    fn names_are_let_through_only_as_listed() {
        let r = rules(&["crates.io", "*.pythonhosted.org"]);
        assert_eq!(r.refuse("crates.io", 443), None);
        assert_eq!(r.refuse("CRATES.IO.", 443), None);
        assert_eq!(r.refuse("files.pythonhosted.org", 443), None);
        assert_eq!(r.refuse("pythonhosted.org", 80), None);
        assert!(r.refuse("evil-crates.io", 443).is_some());
        assert!(r.refuse("static.crates.io", 443).is_some(), "a name, not its subdomains, unless *.");
        assert!(r.refuse("crates.io", 22).unwrap().contains("port 22"));
        assert!(r.refuse("1.1.1.1", 443).unwrap().contains("address"));
        assert!(r.refuse("[::1]", 443).unwrap().contains("address"));
    }

    #[test]
    fn only_public_addresses() {
        for a in ["127.0.0.1", "10.1.2.3", "192.168.1.1", "172.16.0.1", "169.254.1.1", "100.64.0.1", "0.0.0.0", "::1", "fd00::1", "fe80::1", "::ffff:127.0.0.1"] {
            assert!(!public(a.parse().unwrap()), "{a}");
        }
        for a in ["1.1.1.1", "151.101.1.1", "2606:4700::1111"] {
            assert!(public(a.parse().unwrap()), "{a}");
        }
    }

    #[tokio::test]
    async fn listed_hosts_are_reached_by_http_and_connect_and_others_refused() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        // An upstream that answers once with what it was asked.
        let upstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let up = upstream.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut c, _)) = upstream.accept().await {
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = c.read(&mut buf).await.unwrap_or(0);
                    let first = String::from_utf8_lossy(&buf[..n]).lines().next().unwrap_or_default().to_string();
                    let _ = c.write_all(format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n{first}", first.len()).as_bytes()).await;
                });
            }
        });
        let rules = Arc::new(Rules {
            hosts: vec!["allowed.test".into()],
            ports: vec![up.port()],
            permit_private: true,
            resolve: Arc::new(move |_h: &str, _p: u16| Box::pin(async move { vec![up] })),
        });
        let port = listen(rules).unwrap();
        let ask = |req: String| async move {
            let mut c = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            c.write_all(req.as_bytes()).await.unwrap();
            let mut out = String::new();
            let _ = c.read_to_string(&mut out).await;
            out
        };
        let plain = ask(format!("GET http://allowed.test:{}/x?y=1 HTTP/1.1\r\nhost: allowed.test\r\nproxy-connection: keep-alive\r\n\r\n", up.port())).await;
        assert!(plain.ends_with("GET /x?y=1 HTTP/1.1"), "sent on in origin form: {plain}");
        let mut c = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        c.write_all(format!("CONNECT allowed.test:{} HTTP/1.1\r\n\r\n", up.port()).as_bytes()).await.unwrap();
        let mut head = [0u8; 39];
        c.read_exact(&mut head).await.unwrap();
        assert_eq!(&head, b"HTTP/1.1 200 Connection established\r\n\r\n");
        c.write_all(b"TUNNELLED\r\n\r\n").await.unwrap();
        let mut out = String::new();
        let _ = c.read_to_string(&mut out).await;
        assert!(out.ends_with("TUNNELLED"), "{out}");
        let refused = ask(format!("GET http://other.test:{}/ HTTP/1.1\r\n\r\n", up.port())).await;
        assert!(refused.starts_with("HTTP/1.1 403") && refused.contains("not in the sandbox's allow_hosts"), "{refused}");
    }

    #[tokio::test]
    async fn a_name_leading_to_this_machine_is_refused() {
        let r = rules(&["localhost"]);
        let e = reach(&r, "localhost", 443).await.unwrap_err().to_string();
        assert!(e.contains("this machine or a private network"), "{e}");
    }
}
