//! prima: an agent harness that leaves the decisions to the model (after Freehand) and keeps a boundary around
//! what it can do (a sandbox, and an auto-mode reviewer for commands that leave it).

pub mod agent;
pub mod anthropic;
pub mod api;
pub mod bash;
pub mod broker;
pub mod calltrace;
pub mod chat;
pub mod classifier;
pub mod compaction;
pub mod config;
pub mod cursors;
pub mod fake;
pub mod gate;
pub mod hooks;
pub mod journal;
pub mod ledger;
pub mod mcp;
pub mod mcp_pool;
pub mod meter;
pub mod netproxy;
pub mod openai;
pub mod provider;
pub mod sandbox;
pub mod session;
pub mod skills;
pub mod snapshot;
pub mod subagents;
pub mod transcript;
