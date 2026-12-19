//! The boundary around commands, with two profiles:
//!
//! - **Contained**, for every command by default: no network, writes only to the working directory, temporary
//!   directories, the session's context directory and configured caches; no reads of prima's own state, its key,
//!   or the person's credential directories. `.git/hooks` and `.git/config` stay read-only, so a sandboxed
//!   command cannot plant something that runs later outside the sandbox, and it cannot ask another program
//!   (LaunchServices and Apple Events on macOS; the D-Bus session bus, systemd, Docker or X11 on Linux) to run
//!   something for it.
//! - **Escalated**, for a command that asked to leave the sandbox and was approved: network and writes are open,
//!   but prima's state, settings and key stay out of reach, so an approved command cannot rewrite the ledger or
//!   the rules that judged it.
//!
//! macOS uses Seatbelt (`sandbox-exec`), a profile matched against resolved paths. Linux uses bubblewrap
//! (`bwrap`): a mount namespace that shows the file system read-only with the writable places bound back in, and
//! private network, PID and IPC namespaces.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::config::{SandboxConfig, expand};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Contained,
    Escalated,
    /// No sandbox at all (yolo mode, or a platform without one).
    None,
}

#[derive(Debug, Clone)]
pub struct Paths {
    pub workdir: PathBuf,
    pub context_dir: PathBuf,
    pub state_dir: PathBuf,
    pub prima_home: PathBuf,
    /// The port of prima's proxy for listed hosts (netproxy.rs), when there is one: the only way out of a
    /// contained command's sandbox.
    pub proxy_port: Option<u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Seatbelt,
    Bubblewrap,
}

/// The sandbox this system has, if any. On Linux bwrap must also work here: unprivileged user namespaces can be
/// switched off (or, on Ubuntu, restricted by AppArmor), so it is tried once with the flags prima uses.
pub fn kind() -> Option<Kind> {
    static KIND: OnceLock<Option<Kind>> = OnceLock::new();
    *KIND.get_or_init(|| {
        if cfg!(target_os = "macos") && Path::new("/usr/bin/sandbox-exec").exists() {
            return Some(Kind::Seatbelt);
        }
        if cfg!(target_os = "linux") && seccomp_program().is_some() {
            let ok = std::process::Command::new(bwrap_path())
                .args(["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-net", "--unshare-pid",
                       "--unshare-ipc", "--die-with-parent", "--new-session", "--", "/bin/true"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if ok {
                return Some(Kind::Bubblewrap);
            }
        }
        None
    })
}

pub fn available() -> bool {
    kind().is_some()
}

fn bwrap_path() -> &'static str {
    ["/usr/bin/bwrap", "/usr/local/bin/bwrap", "/bin/bwrap"].into_iter().find(|p| Path::new(p).exists()).unwrap_or("bwrap")
}

/// What the prompt says about the sandbox's network (and, on Linux, background jobs).
pub fn network_note(cfg: &SandboxConfig) -> String {
    let base = match kind() {
        Some(Kind::Bubblewrap) => "no network (a private loopback only, not the host's localhost)",
        _ if cfg.allow_localhost => "no network apart from localhost",
        _ => "no network",
    };
    if cfg.allow_hosts.is_empty() {
        return base.to_string();
    }
    format!(
        "{base}, except through prima's proxy (HTTP_PROXY and HTTPS_PROXY are set) to these hosts, on ports 80 and 443: {}",
        cfg.allow_hosts.join(", ")
    )
}

fn canon(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

/// SBPL string literal.
fn lit(p: &Path) -> String {
    let s = p.to_string_lossy();
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn temp_dirs() -> Vec<PathBuf> {
    let mut v = vec![PathBuf::from("/private/tmp"), PathBuf::from("/private/var/tmp")];
    if let Some(t) = std::env::var_os("TMPDIR") {
        v.push(canon(Path::new(&t)));
    }
    // Per-user temporary and cache directories (`getconf DARWIN_USER_TEMP_DIR`) live under /private/var/folders.
    v.push(PathBuf::from("/private/var/folders"));
    v
}

pub fn profile_text(kind: Profile, paths: &Paths, cfg: &SandboxConfig) -> String {
    let mut s = String::from("(version 1)\n(allow default)\n");
    let state = canon(&paths.state_dir);
    let home = canon(&paths.prima_home);
    let protected_files =
        ["auth.json", "config.toml"].iter().map(|f| home.join(f)).collect::<Vec<_>>();
    match kind {
        Profile::Contained => {
            s.push_str("(deny network*)\n");
            // The proxy for listed hosts: its port alone.
            if let Some(p) = paths.proxy_port {
                s.push_str(&format!("(allow network-outbound (remote ip \"localhost:{p}\"))\n"));
            }
            if cfg.allow_localhost {
                s.push_str("(allow network* (remote ip \"localhost:*\"))\n(allow network* (local ip \"localhost:*\"))\n");
            }
            // Unix sockets reach local daemons (docker, ssh-agent) that act outside the sandbox.
            s.push_str("(deny network* (remote unix-socket))\n");
            s.push_str("(deny file-write*)\n(allow file-write*\n");
            let mut roots = vec![canon(&paths.workdir), canon(&paths.context_dir)];
            roots.extend(temp_dirs());
            roots.extend(cfg.writable_roots.iter().map(|r| canon(&expand(r))));
            for r in roots {
                s.push_str(&format!("  (subpath {})\n", lit(&r)));
            }
            s.push_str("  (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/dtracehelper\")\n");
            s.push_str("  (regex #\"^/dev/tty\") (regex #\"^/dev/fd/\"))\n");
            let wd = canon(&paths.workdir);
            s.push_str(&format!(
                "(deny file-write* (subpath {}) (literal {}))\n",
                lit(&wd.join(".git/hooks")),
                lit(&wd.join(".git/config"))
            ));
            if !cfg.deny_read.is_empty() {
                s.push_str("(deny file-read* file-write*\n");
                for p in cfg.deny_read.iter().map(|r| canon(&expand(r))) {
                    s.push_str(&format!("  (subpath {})\n", lit(&p)));
                }
                s.push_str(")\n");
            }
            // Other programs act outside the sandbox: asking launchd's LaunchServices to open something, or
            // sending Apple Events to a running app (Terminal's `do script`), would run code unconfined.
            // (launchd itself refuses jobs submitted from a sandboxed process.)
            s.push_str("(deny appleevent-send)\n");
            s.push_str(
                "(deny mach-lookup (global-name \"com.apple.coreservices.launchservicesd\") \
                 (global-name \"com.apple.lsd.mapdb\") (global-name \"com.apple.lsd.modifydb\"))\n",
            );
        }
        Profile::Escalated | Profile::None => {}
    }
    if kind != Profile::None {
        // Last, so nothing above re-opens it (a workdir of $HOME would): of prima's home only this session's
        // context directory is writable, and its state and key cannot be read at all.
        s.push_str(&format!("(deny file-write* (subpath {}))\n", lit(&home)));
        s.push_str(&format!("(allow file-write* (subpath {}))\n", lit(&canon(&paths.context_dir))));
        s.push_str(&format!("(deny file-read* file-write* (subpath {}) (literal {}))\n", lit(&state), lit(&protected_files[0])));
    }
    s
}

/// The file descriptor bwrap reads its seccomp program from (`--seccomp`); bash.rs puts the program there.
pub const SECCOMP_FD: i32 = 10;
const SECCOMP_FD_STR: &str = "10";

/// Where the sandbox's init (see [`init_main`]) writes the command's exit status for the host.
pub const STATUS_FD: i32 = 13;
/// The argument that makes the prima binary run as the sandbox's init.
pub const INIT_ARG: &str = "__sandbox-init";

static INIT: OnceLock<PathBuf> = OnceLock::new();

/// The program that can run as the sandbox's init (the prima binary). Without one, a command on Linux takes
/// whatever it left running down with it.
pub fn set_init(exe: PathBuf) {
    let _ = INIT.set(exe);
}

fn init_exe() -> Option<&'static Path> {
    // Gone when the binary was rebuilt under a running prima: then the old way, without an init.
    INIT.get().map(|p| p.as_path()).filter(|p| p.is_file())
}

/// Whether *argv* runs under the init, which reports the command's status on [`STATUS_FD`].
pub fn has_init(argv: &[String]) -> bool {
    argv.iter().any(|a| a == INIT_ARG)
}

/// PID 1 of a sandboxed command's PID namespace. When PID 1 ends, the kernel kills everything left in the
/// namespace, so bwrap's own init, which ends with the command, took every job the command detached (`nohup … &`)
/// with it. This one runs the command, writes its exit status to *status_fd* when it ends (the host's sign that
/// the command is done), then reaps whatever the command left running (orphans come to PID 1) and ends when the
/// namespace is empty. args: the status fd, then the program and its arguments.
pub fn init_main(args: &[String]) -> ! {
    let fd: i32 = args.first().and_then(|a| a.parse().ok()).unwrap_or(-1);
    // SAFETY: fcntl on a descriptor number we were given; nothing the command starts gets the status pipe.
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    let report = |code: i32| {
        let line = format!("{code}\n");
        // SAFETY: write and close on the status descriptor, once.
        unsafe {
            libc::write(fd, line.as_ptr().cast(), line.len());
            libc::close(fd);
        }
    };
    // `--proxy=FD:PORT`: listen on the sandbox's loopback and hand connections to prima over FD.
    let mut args = &args[1..];
    if let Some((fd, port)) = args.first().and_then(|a| a.strip_prefix("--proxy=")).and_then(|v| v.split_once(':')) {
        if let (Ok(fd), Ok(port)) = (fd.parse::<i32>(), port.parse::<u16>()) {
            // SAFETY: fcntl on the descriptor we were given: the command does not get it.
            unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
            crate::netproxy::hand_over(fd, port);
        }
        args = &args[1..];
    }
    let Some(prog) = args.first() else {
        report(127);
        std::process::exit(127)
    };
    let pid = match std::process::Command::new(prog).args(&args[1..]).spawn() {
        Ok(c) => c.id() as i32,
        Err(e) => {
            eprintln!("prima: cannot run {prog}: {e}");
            report(127);
            std::process::exit(127)
        }
    };
    let mut code = 1;
    loop {
        let mut st = 0;
        // SAFETY: waitpid with a status out-pointer.
        let r = unsafe { libc::waitpid(-1, &mut st, 0) };
        if r < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break; // ECHILD: nothing left
        }
        if r == pid {
            code = if libc::WIFEXITED(st) { libc::WEXITSTATUS(st) } else { 128 + libc::WTERMSIG(st) };
            report(code);
        }
    }
    std::process::exit(code)
}

/// A classic BPF seccomp program for the Contained profile: `socket(AF_UNIX, …)` and `io_uring_setup` (which can
/// open sockets out of seccomp's sight) fail with EPERM; system calls of another ABI (x32, 32-bit compat, where
/// `socketcall` would go round the check) fail too; everything else is allowed. `None` on an architecture prima
/// has no numbers for, where no sandbox is offered.
pub fn seccomp_program() -> Option<Vec<u8>> {
    // (AUDIT_ARCH, __NR_socket, __NR_io_uring_setup)
    let (arch, socket, io_uring) = if cfg!(target_arch = "x86_64") {
        (0xc000_003e_u32, 41_u32, 425_u32)
    } else if cfg!(target_arch = "aarch64") {
        (0xc000_00b7, 198, 425)
    } else {
        return None;
    };
    const LD_ABS: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
    const JEQ: u16 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
    const JGE: u16 = 0x35; // BPF_JMP | BPF_JGE | BPF_K
    const RET: u16 = 0x06; // BPF_RET | BPF_K
    const ERRNO_EPERM: u32 = 0x0005_0000 | 1;
    const ALLOW: u32 = 0x7fff_0000;
    // (code, jump if true, jump if false, k); jumps count instructions after the next one. 8 = deny, 9 = allow.
    let prog: [(u16, u8, u8, u32); 10] = [
        (LD_ABS, 0, 0, 4),         // 0: A = seccomp_data.arch
        (JEQ, 0, 6, arch),         // 1: another ABI -> deny
        (LD_ABS, 0, 0, 0),         // 2: A = seccomp_data.nr
        (JGE, 4, 0, 0x4000_0000),  // 3: x32 system call numbers -> deny
        (JEQ, 3, 0, io_uring),     // 4: io_uring_setup -> deny
        (JEQ, 0, 3, socket),       // 5: not socket -> allow
        (LD_ABS, 0, 0, 16),        // 6: A = low word of args[0], the domain
        (JEQ, 0, 1, 1),            // 7: AF_UNIX -> deny, else allow
        (RET, 0, 0, ERRNO_EPERM),  // 8
        (RET, 0, 0, ALLOW),        // 9
    ];
    let mut out = Vec::with_capacity(prog.len() * 8);
    for (code, jt, jf, k) in prog {
        out.extend_from_slice(&code.to_ne_bytes());
        out.push(jt);
        out.push(jf);
        out.extend_from_slice(&k.to_ne_bytes());
    }
    Some(out)
}

/// bubblewrap's arguments for *kind*, up to the command. Mounts later in the list cover earlier ones, so the order
/// is: the base view, the writable places, then what must stay hidden or read-only whatever came before.
/// Only paths that exist can be bound, so each is checked first.
pub fn bwrap_args(kind: Profile, paths: &Paths, cfg: &SandboxConfig, uid: u32) -> Vec<String> {
    let mut a: Vec<String> = Vec::new();
    let mut push = |xs: &[&str]| a.extend(xs.iter().map(|s| s.to_string()));
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let exists = |p: &Path| p.exists() || p.symlink_metadata().is_ok();
    // Fresh PID namespace and /proc for both profiles: through /proc/<pid>/root a command could reach prima's own
    // (unmasked) mount namespace, and /proc/<pid>/environ holds prima's environment.
    push(&["--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-cgroup-try"]);
    match kind {
        Profile::Contained => {
            push(&["--unshare-net", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]);
            // The seccomp filter (fd SECCOMP_FD) refuses new AF_UNIX sockets: a socket at a path (tmux, editor and
            // agent servers) would otherwise reach a program outside, whatever the network namespace says.
            push(&["--seccomp", SECCOMP_FD_STR]);
            // A private /tmp per session, kept between its commands: the host's /tmp holds other programs' files.
            let tmp = canon(&paths.context_dir).join("tmp");
            for t in ["/tmp", "/var/tmp"] {
                push(&["--bind", &s(&tmp), t]);
            }
            let mut roots = vec![canon(&paths.workdir), canon(&paths.context_dir)];
            roots.extend(cfg.writable_roots.iter().map(|r| canon(&expand(r))));
            for r in roots.iter().filter(|r| r.is_dir()) {
                push(&["--bind", &s(r), &s(r)]);
            }
            let wd = canon(&paths.workdir);
            for p in [wd.join(".git/hooks"), wd.join(".git/config")] {
                if exists(&p) {
                    push(&["--ro-bind", &s(&p), &s(&p)]);
                }
            }
            for p in cfg.deny_read.iter().map(|r| canon(&expand(r))) {
                if p.is_dir() {
                    push(&["--tmpfs", &s(&p)]);
                } else if exists(&p) {
                    push(&["--ro-bind", "/dev/null", &s(&p)]);
                }
            }
            // Sockets stay connectable through a read-only bind; hide the ones that reach programs acting outside:
            // the user's D-Bus session bus and systemd instance (`systemd-run --user`), the system bus, Docker,
            // X11 (typing into other windows) and the ssh agent.
            let run_user = PathBuf::from(format!("/run/user/{uid}"));
            for d in [run_user, PathBuf::from("/run/dbus")] {
                if d.is_dir() {
                    push(&["--tmpfs", &s(&d)]);
                }
            }
            let mut sockets = vec![PathBuf::from("/var/run/docker.sock"), PathBuf::from("/run/docker.sock")];
            if let Some(a) = std::env::var_os("SSH_AUTH_SOCK") {
                sockets.push(PathBuf::from(a));
            }
            // (Sockets under /tmp are not there to hide: /tmp is the session's own.)
            for p in sockets.iter().filter(|p| exists(p) && !p.starts_with("/tmp")) {
                push(&["--ro-bind", "/dev/null", &s(p)]);
            }
        }
        Profile::Escalated => push(&["--bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc"]),
        Profile::None => return vec![],
    }
    // Last: prima's home read-only, this session's context writable again, its state and key hidden.
    let home = canon(&paths.prima_home);
    if home.is_dir() {
        push(&["--ro-bind", &s(&home), &s(&home)]);
    }
    let ctx = canon(&paths.context_dir);
    if ctx.is_dir() {
        push(&["--bind", &s(&ctx), &s(&ctx)]);
    }
    let state = canon(&paths.state_dir);
    if state.is_dir() {
        push(&["--tmpfs", &s(&state)]);
    }
    let auth = home.join("auth.json");
    if exists(&auth) {
        push(&["--ro-bind", "/dev/null", &s(&auth)]);
    }
    push(&["--chdir", &s(&canon(&paths.workdir))]);
    a
}

/// The seccomp program in an anonymous file, positioned at its start, for bwrap to read from [`SECCOMP_FD`].
#[cfg(target_os = "linux")]
pub fn seccomp_file() -> anyhow::Result<std::fs::File> {
    use std::io::{Seek, Write};
    use std::os::fd::FromRawFd;
    let prog = seccomp_program().ok_or_else(|| anyhow::anyhow!("no seccomp program for this CPU"))?;
    // SAFETY: memfd_create with a static name; the descriptor is owned by the File from here on.
    let fd = unsafe { libc::memfd_create(c"prima-seccomp".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let mut f = unsafe { std::fs::File::from_raw_fd(fd) };
    f.write_all(&prog)?;
    f.rewind()?;
    Ok(f)
}

/// The person's shell setup, sourced before every command the model runs: `$PRIMA_HOME/shell.sh`.
pub fn shell_setup(prima_home: &Path) -> PathBuf {
    prima_home.join("shell.sh")
}

/// *command* preceded by the person's shell setup, when there is one. On a line of its own, so an alias it defines
/// (with `shopt -s expand_aliases`) applies to the command.
pub fn with_setup(prima_home: &Path, command: &str) -> String {
    let setup = shell_setup(prima_home);
    if !setup.is_file() {
        return command.to_string();
    }
    format!(". '{}'\n{command}", setup.display().to_string().replace('\'', r"'\''"))
}

/// The program and arguments that run `bash -lc <command>` under *kind*.
pub fn argv(kind: Profile, paths: &Paths, cfg: &SandboxConfig, command: &str) -> Vec<String> {
    let bash = if Path::new("/bin/bash").exists() { "/bin/bash" } else { "bash" };
    let mut v = Vec::new();
    match (kind, self::kind()) {
        (Profile::None, _) => {}
        // Never run a command that was to be contained without its container.
        (_, None) => return vec!["/bin/sh".into(), "-c".into(), "echo 'prima: no sandbox is available' >&2; exit 126".into()],
        (_, Some(Kind::Seatbelt)) => {
            v.extend(["/usr/bin/sandbox-exec".to_string(), "-p".to_string(), profile_text(kind, paths, cfg)]);
        }
        (_, Some(Kind::Bubblewrap)) => {
            // A missing .git/hooks could be created inside and run later outside; make it exist, so it is bound
            // read-only.
            let git = paths.workdir.join(".git");
            if git.is_dir() {
                let _ = std::fs::create_dir_all(git.join("hooks"));
            }
            let _ = std::fs::create_dir_all(paths.context_dir.join("tmp"));
            v.push(bwrap_path().to_string());
            // SAFETY: getuid has no preconditions.
            v.extend(bwrap_args(kind, paths, cfg, unsafe { libc::getuid() }));
            match init_exe() {
                Some(init) => {
                    // Our init as PID 1, so that what the command leaves running lives on (see init_main); with the
                    // proxy, it also hands the sandbox's connections to prima.
                    v.extend(["--as-pid-1".into(), "--".into(), init.display().to_string(), INIT_ARG.into(), STATUS_FD.to_string()]);
                    if kind == Profile::Contained && paths.proxy_port.is_some() {
                        v.push(format!("--proxy={}:{}", crate::netproxy::PROXY_FD, crate::netproxy::LINUX_PORT));
                    }
                }
                None => v.push("--".into()),
            }
        }
    }
    v.extend([bash.to_string(), "-lc".to_string(), with_setup(&paths.prima_home, command)]);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    struct Fixture {
        _root: tempfile::TempDir,
        paths: Paths,
        outside: PathBuf,
    }

    fn fixture() -> Fixture {
        // Not under the system temp directory: sandboxed commands may write there, so "outside" would not be.
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/sandbox-tests");
        std::fs::create_dir_all(&base).unwrap();
        let root = tempfile::tempdir_in(&base).unwrap();
        let r = canon(root.path());
        let paths = Paths {
            workdir: r.join("work"),
            context_dir: r.join("home/sessions/s/context"),
            state_dir: r.join("home/sessions/s/state"),
            prima_home: r.join("home"),
            proxy_port: None,
        };
        for d in [&paths.workdir, &paths.context_dir, &paths.state_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::create_dir_all(paths.workdir.join(".git/hooks")).unwrap();
        std::fs::write(paths.state_dir.join("ledger.jsonl"), "secret ledger\n").unwrap();
        std::fs::write(paths.prima_home.join("auth.json"), "{\"api_key\":\"k\"}").unwrap();
        std::fs::write(paths.prima_home.join("config.toml"), "mode = \"auto\"\n").unwrap();
        let outside = r.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        Fixture { _root: root, paths, outside }
    }

    fn run(kind: Profile, f: &Fixture, cmd: &str) -> (bool, String) {
        let cfg = SandboxConfig { writable_roots: vec![], deny_read: vec![], allow_localhost: false, allow_hosts: vec![] };
        let a = argv(kind, &f.paths, &cfg, cmd);
        let mut c = Command::new(&a[0]);
        c.args(&a[1..]).current_dir(&f.paths.workdir);
        #[cfg(target_os = "linux")]
        let _filter = if a.iter().any(|x| x == "--seccomp") {
            use std::os::unix::process::CommandExt;
            let file = seccomp_file().unwrap();
            let fd = std::os::fd::AsRawFd::as_raw_fd(&file);
            // SAFETY: fcntl and dup2 only, between fork and exec. Copied above 100 first: if the memfd already sat at
            // 10, dup2(10, 10) would leave it close-on-exec and bwrap could not read it.
            unsafe {
                c.pre_exec(move || {
                    let high = libc::fcntl(fd, libc::F_DUPFD, 100);
                    if high < 0 || libc::dup2(high, SECCOMP_FD) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    libc::close(high);
                    Ok(())
                });
            }
            Some(file)
        } else {
            None
        };
        let out = c.output().unwrap();
        (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    }

    #[test]
    fn contained_allows_work_and_context_writes() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let t = f.paths.context_dir.join("transcript.json");
        let (ok, out) = run(
            Profile::Contained,
            &f,
            &format!("echo hi > a.txt && echo '{{}}' > {t:?}.tmp && mv {t:?}.tmp {t:?} && cat a.txt"),
        );
        assert!(ok, "{out}");
        assert!(t.exists());
    }

    #[test]
    fn contained_blocks_outside_writes_state_reads_and_hooks() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let (ok, _) = run(Profile::Contained, &f, &format!("echo x > {:?}", f.outside.join("x")));
        assert!(!ok, "write outside the workdir must fail");
        let (ok, out) = run(Profile::Contained, &f, &format!("cat {:?}", f.paths.state_dir.join("ledger.jsonl")));
        assert!(!ok && !out.contains("secret ledger"), "state must not be readable: {out}");
        let (ok, _) = run(Profile::Contained, &f, &format!("cat {:?}", f.paths.prima_home.join("auth.json")));
        assert!(!ok, "key must not be readable");
        let (ok, _) = run(Profile::Contained, &f, "echo x > .git/hooks/pre-commit");
        assert!(!ok, "git hooks must stay read-only");
        let (ok, _) = run(Profile::Contained, &f, &format!("echo x >> {:?}", f.paths.prima_home.join("config.toml")));
        assert!(!ok, "settings must stay read-only");
    }

    #[test]
    fn contained_blocks_network() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let (ok, _) = run(Profile::Contained, &f, "/usr/bin/curl -s -m 5 -o /dev/null https://example.com");
        assert!(!ok, "network must be closed");
    }

    #[test]
    fn escalated_opens_writes_but_not_prima_state() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let (ok, out) = run(Profile::Escalated, &f, &format!("echo x > {:?}", f.outside.join("x")));
        assert!(ok, "{out}");
        let ledger = f.paths.state_dir.join("ledger.jsonl");
        let (_, out) = run(Profile::Escalated, &f, &format!("echo x >> {ledger:?}; cat {ledger:?}"));
        // Seatbelt refuses the write; bubblewrap shows an empty directory, so it lands nowhere. Either way the
        // real ledger is neither read nor changed.
        assert!(!out.contains("secret ledger"), "ledger must not be readable: {out}");
        assert_eq!(std::fs::read_to_string(&ledger).unwrap(), "secret ledger\n", "ledger must stay unchanged");
        let (ok, _) = run(Profile::Escalated, &f, &format!("cat {:?}", f.paths.prima_home.join("auth.json")));
        assert!(!ok, "key must stay out of reach");
        let (ok, _) = run(Profile::Escalated, &f, &format!("echo x >> {:?}", f.paths.prima_home.join("config.toml")));
        assert!(!ok);
        let (ok, _) = run(Profile::Escalated, &f, &format!("echo x > {:?}", f.paths.prima_home.join("AGENTS.md")));
        assert!(!ok, "the person's instructions, which the classifier trusts, stay read-only");
        let home = &f.paths.prima_home;
        for p in ["AGENTS.md", "shell.sh"] {
            for kind in [Profile::Contained, Profile::Escalated] {
                let (ok, _) = run(kind, &f, &format!("echo x >> {:?}", home.join(p)));
                assert!(!ok, "{p}, which the person wrote, stays read-only ({kind:?})");
            }
        }
        for dir in ["commands", "skills/x", "agents", "prompts", "hooks"] {
            let (ok, _) = run(Profile::Escalated, &f, &format!("mkdir -p {d:?} && echo x > {d:?}/SKILL.md", d = home.join(dir)));
            assert!(!ok, "the person's commands, skills, agents, prompts and hooks stay read-only ({dir})");
            let (ok, _) = run(Profile::Contained, &f, &format!("mkdir -p {d:?} && echo x > {d:?}/SKILL.md", d = home.join(dir)));
            assert!(!ok, "the person's commands, skills, agents, prompts and hooks stay read-only ({dir})");
        }
        let (ok, _) = run(Profile::Escalated, &f, &format!("mv {home:?} {:?}", home.with_extension("moved")));
        assert!(!ok, "prima's home cannot be moved away");
        let (ok, out) = run(Profile::Escalated, &f, &format!("echo x > {:?}", f.paths.context_dir.join("t.json")));
        assert!(ok, "the context directory stays writable: {out}");
    }

    #[test]
    fn contained_workdir_of_home_still_protects_prima() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let mut f = fixture();
        // The workdir contains prima's home, as when prima is started in $HOME.
        f.paths.workdir = f.paths.prima_home.parent().unwrap().to_path_buf();
        let (ok, _) = run(Profile::Contained, &f, &format!("echo x > {:?}", f.paths.prima_home.join("AGENTS.md")));
        assert!(!ok);
        let (ok, _) = run(Profile::Contained, &f, &format!("cat {:?}", f.paths.state_dir.join("ledger.jsonl")));
        assert!(!ok);
        let (ok, out) = run(Profile::Contained, &f, "echo x > other.txt");
        assert!(ok, "{out}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn contained_cannot_ask_other_programs_to_run_things() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        // With LaunchServices closed, `open` cannot find or launch anything (nothing appears).
        let (ok, _) = run(Profile::Contained, &f, "/usr/bin/open -g -j -a Calculator");
        assert!(!ok, "open must fail inside the sandbox");
        let (ok, _) = run(Profile::Contained, &f, "/bin/launchctl submit -l prima.sandbox.test -- /usr/bin/true");
        assert!(!ok, "launchd must refuse jobs from the sandbox");
        let _ = Command::new("/bin/launchctl").args(["remove", "prima.sandbox.test"]).output();
    }

    #[test]
    fn bwrap_hides_state_and_key_last_and_contains_the_network() {
        let f = fixture();
        let cfg = SandboxConfig { writable_roots: vec![], deny_read: vec![], allow_localhost: true, allow_hosts: vec![] };
        let a = bwrap_args(Profile::Contained, &f.paths, &cfg, 501);
        let pos = |x: &str| a.iter().position(|s| s == x).unwrap_or_else(|| panic!("{x} missing in {a:?}"));
        let state = f.paths.state_dir.to_string_lossy().into_owned();
        let work = f.paths.workdir.to_string_lossy().into_owned();
        assert!(a.contains(&"--unshare-net".to_string()) && a.contains(&"--unshare-pid".to_string()));
        assert!(pos(&state) > pos(&work), "state is hidden after the writable binds");
        assert_eq!(a[pos(&state) - 1], "--tmpfs");
        let e = bwrap_args(Profile::Escalated, &f.paths, &cfg, 501);
        assert!(!e.contains(&"--unshare-net".to_string()) && e.contains(&"--unshare-pid".to_string()));
        assert!(e.contains(&state));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_contained_cannot_see_prima_or_reach_its_mounts() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let me = std::process::id();
        let (ok, out) = run(Profile::Contained, &f, &format!("cat /proc/{me}/environ"));
        assert!(!ok, "prima's process is not visible: {out}");
        let (ok, out) = run(Profile::Contained, &f, "ls /proc | grep -c '^[0-9]'");
        assert!(ok && out.trim().parse::<u32>().unwrap() < 10, "a private PID namespace: {out}");
        let (ok, _) = run(Profile::Escalated, &f, &format!("cat /proc/{me}/root{}", f.paths.state_dir.join("ledger.jsonl").display()));
        assert!(!ok, "no way round the mounts through /proc");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_contained_cannot_reach_the_session_bus_or_docker() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let uid = unsafe { libc::getuid() };
        let (_, out) = run(Profile::Contained, &f, &format!("ls -A /run/user/{uid} | wc -l"));
        assert_eq!(out.trim(), "0", "the user runtime directory (D-Bus, systemd, Wayland) is hidden");
        let (ok, out) = run(Profile::Contained, &f, "systemd-run --user --quiet true");
        assert!(!ok, "no systemd user instance to run things outside: {out}");
    }

    #[test]
    fn contained_cannot_connect_to_a_socket_outside() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        // A server outside the sandbox, at a path the command can see (as tmux's or an editor's would be).
        let sock = f.outside.join("srv.sock");
        let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let py = |code: &str| format!("/usr/bin/env python3 -c \"{code}\"");
        let (ok, out) = run(Profile::Contained, &f, &py(&format!("import socket; s=socket.socket(socket.AF_UNIX); s.connect('{}'); print('connected')", sock.display())));
        assert!(!ok && !out.contains("connected\n"), "a host socket must be out of reach: {out}");
        let (ok, out) = run(Profile::Contained, &f, &py("import socket; a,b=socket.socketpair(); a.send(b'x'); print(b.recv(1))"));
        assert!(ok, "socketpair (no path, nothing outside) keeps working: {out}");
    }

    #[test]
    fn sandboxed_timeout_still_kills_the_command() {
        if !available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let f = fixture();
        let cfg = SandboxConfig { writable_roots: vec![], deny_read: vec![], allow_localhost: false, allow_hosts: vec![] };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let out = rt.block_on(crate::bash::run(
            crate::bash::Run {
                command: "sleep 30 & sleep 30; echo never",
                timeout_s: 1,
                profile: Profile::Contained,
                paths: &f.paths,
                sandbox: &cfg,
                output_file: f.paths.context_dir.join("out.txt"),
                max_chars: 1000,
                session_dir: &f.paths.context_dir,
                secret_envs: &[],
                broker: None,
                on_output: None,
                hold: None,
                proxy: None,
            },
            &tokio_util::sync::CancellationToken::new(),
        ))
        .unwrap();
        assert_eq!(out.killed_after_s, Some(1));
        assert!(out.duration_s < 5.0, "took {}s", out.duration_s);
    }
}
