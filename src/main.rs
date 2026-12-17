use agent_rs::cli;
use agent_rs::tools::anonymous_browser_session::shutdown_browser_session;
use agent_rs::tools::browser::shutdown_browser_tabs;
use clap::Parser;

fn main() -> std::process::ExitCode {
    let args = cli::Args::parse();
    #[cfg(target_os = "macos")]
    if args.computer {
        // AppKit's workspace notifications (especially app switches) depend
        // on the real main run loop. Keep it serviced while Rust runs the CLI.
        let cli = std::thread::spawn(move || run(args));
        while !cli.is_finished() {
            // SAFETY: This is the process's main thread, as required by AppKit.
            unsafe { agent_computer_pump_main_loop() };
        }
        return cli.join().unwrap_or(std::process::ExitCode::FAILURE);
    }
    run(args)
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn agent_computer_pump_main_loop();
}

#[tokio::main]
async fn run(args: cli::Args) -> std::process::ExitCode {
    let result = cli::run_from_cli_args(args).await;
    shutdown_browser_session().await;
    shutdown_browser_tabs().await;
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            std::process::ExitCode::from(1)
        }
    }
}
