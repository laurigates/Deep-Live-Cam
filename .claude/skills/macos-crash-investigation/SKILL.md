---
name: macos-crash-investigation
description: Diagnose a native macOS crash (exit 139/133, SIGSEGV, SIGTRAP) with the justfile debug recipes. Use when the app segfaults with no Python traceback.
---

# macOS Crash Investigation

A native crash kills the interpreter before Python prints a traceback. Use the
justfile `debug` recipes in this order, stopping when one names the cause.

## Execution

1. `just start-faulthandler` runs the app with `PYTHONFAULTHANDLER=1`, which prints
   the Python-level stack at SIGSEGV/SIGFPE/SIGABRT/SIGBUS/SIGILL before the
   interpreter dies. Start here for an exit 139 crash. It does not handle SIGTRAP,
   so for exit 133 go straight to step 2.
2. `just crash-report` parses the most recent `.ips` report in
   `~/Library/Logs/DiagnosticReports/` and prints the exception type, signal, and
   the crashing thread's native backtrace. Use it when the Python-level stack is
   empty.
3. `just crash-list` lists recent `python3*` crash reports so you can pick one.
4. `just start-lldb` launches the app under lldb; type `run`, then `bt` / `frame`
   after the crash.
5. `just start-dyld-trace` prints the last shared libraries loaded before the
   crash, for import-time segfaults in C extensions.

## Known causes

Check the backtrace against the crash causes recorded in
`.claude/rules/cross-platform.md`: `cv2.VideoCapture` camera probing on macOS
(OBSENSOR backend), `subprocess`/`fork()` after AVFoundation init, and tkinter
calls from background threads (§ Tkinter Thread Safety).
