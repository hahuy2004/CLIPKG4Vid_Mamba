"""Shared per-original-query latency reports (seconds and milliseconds)."""

import contextlib
import logging
import math
import sys
import time
from pathlib import Path
try:
    from .api_cost import API_COST_LABEL, cost_row_text, cost_summary_lines
except ImportError:
    from api_cost import API_COST_LABEL, cost_row_text, cost_summary_lines


TOTAL_LABEL = "Tổng thời gian thực hiện"
MEAN_LABEL = "Thời gian để điền vào trong bảng"


def query_label(video_id, cap_id=None):
    label = str(video_id) + (f"/{cap_id}" if cap_id else "")
    return label.replace("\n", " ").replace("\r", " ")


def duration_text(seconds):
    if seconds is None:
        return "N/A (không có phép đo mới)"
    return f"{seconds:.6f} s ({seconds * 1000:.6f} ms)"


class TimingReport:
    """The table value is sum(successful measured durations) / their count.

    Cached/reused/failed items are explicitly marked and excluded, never
    assigned a fabricated zero latency. File I/O is outside measured spans.
    """

    def __init__(self, stage, scope, pricing=None):
        self.stage = stage
        self.scope = scope
        self.rows = []
        self.notes = []
        self.pricing = pricing

    def add(self, label, seconds=None, status="ok", cost=None):
        if seconds is not None and (seconds < 0 or not math.isfinite(seconds)):
            raise ValueError("Timing duration must be finite and nonnegative.")
        row = {"label": label, "seconds": seconds, "status": status, "cost": cost}
        self.rows.append(row)
        return row

    @property
    def measured(self):
        return [r["seconds"] for r in self.rows
                if r["status"] == "ok" and r["seconds"] is not None]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        values = self.measured
        total = sum(values) if values else None
        mean = total / len(values) if values else None
        lines = [f"Giai đoạn: {self.stage}", f"Phạm vi đo: {self.scope}", ""]
        for row in self.rows:
            status = f" [{row['status']}]" if row["status"] != "ok" else ""
            if self.pricing is not None:
                lines.append(cost_row_text(row, duration_text(row["seconds"])))
            else:
                lines.append(f"{row['label']}: {duration_text(row['seconds'])}{status}")
        lines += [
            "", f"Số query đo mới thành công: {len(values)}",
            f"Số query cache/reuse/lỗi không tính trung bình: {len(self.rows) - len(values)}",
            "Tổng bên dưới là tổng các khoảng đo query, không phải wall-clock toàn chương trình.",
            *self.notes, "",
            f"{TOTAL_LABEL}: {duration_text(total)}",
            f"{MEAN_LABEL}: {duration_text(mean)}",
        ]
        if self.pricing is not None:
            lines.extend(cost_summary_lines(self.rows, self.pricing))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(path)


def print_timing_summary(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for prefix in (TOTAL_LABEL + ":", MEAN_LABEL + ":"):
        print(next(line for line in lines if line.startswith(prefix)))
    cost_line = next((line for line in lines if line.startswith(API_COST_LABEL + ":")), None)
    if cost_line is not None:
        print(cost_line)
        print(next(line for line in lines
                   if line.startswith("Số tiền trung bình/aug query sinh thành công (USD, phân bổ):")))


@contextlib.contextmanager
def measure(device=None):
    def synchronize():
        if device is not None and str(device).startswith("cuda"):
            import torch
            torch.cuda.synchronize(device)

    synchronize()
    watch = type("Measurement", (), {})()
    start = time.perf_counter()
    try:
        yield watch
    finally:
        synchronize()
        watch.seconds = time.perf_counter() - start


class _TeeStream:
    """Mirror Python output to the notebook and flush the sidecar immediately."""

    def __init__(self, console, logfile):
        self.console = console
        self.logfile = logfile

    def write(self, text):
        self.console.write(text)
        if not self.logfile.closed:
            self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        if not self.logfile.closed:
            self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def run_quiet_cli(main, only_with_timing_flag=False, live_output=False):
    """Save progress, optionally mirror it live, and print the final summaries."""
    argv = sys.argv[1:]
    if any(flag in argv for flag in ("-h", "--help", "--dry_run")):
        return main()
    has_flag = any(a == "--timing_log" or a.startswith("--timing_log=") for a in argv)
    if only_with_timing_flag and not has_flag:
        return main()
    hint = None
    for flag in ("--timing_log", "--output_json", "--output_path",
                 "--output_reference", "--output_csv", "--output_pkl", "--output_dir"):
        for i, value in enumerate(argv):
            if value.startswith(flag + "="):
                hint = value.split("=", 1)[1]
                break
            if value == flag and i + 1 < len(argv):
                hint = argv[i + 1]
                break
        if hint:
            break
    details = Path(str(hint or "timing") + ".console.log")
    details.parent.mkdir(parents=True, exist_ok=True)
    console_stdout, console_stderr = sys.stdout, sys.stderr
    try:
        with details.open("w", encoding="utf-8") as stream:
            stdout = _TeeStream(console_stdout, stream) if live_output else stream
            stderr = _TeeStream(console_stderr, stream) if live_output else stream
            with contextlib.ExitStack() as stack:
                stack.enter_context(contextlib.redirect_stdout(stdout))
                stack.enter_context(contextlib.redirect_stderr(stderr))
                if live_output:
                    # Handlers configured before redirection retain the old
                    # console stream. Mirror them too, without touching files.
                    loggers = [logging.getLogger()] + [
                        item for item in logging.Logger.manager.loggerDict.values()
                        if isinstance(item, logging.Logger)
                    ]
                    seen = set()
                    for logger in loggers:
                        for handler in logger.handlers:
                            if id(handler) in seen or not isinstance(handler, logging.StreamHandler):
                                continue
                            seen.add(id(handler))
                            if isinstance(handler, logging.FileHandler):
                                continue
                            if handler.stream is console_stdout or handler.stream is console_stderr:
                                target = stdout if handler.stream is console_stdout else stderr
                                previous = handler.setStream(target)
                                stack.callback(handler.setStream, previous)
                if live_output:
                    print(f"Log tiến trình: {details}")
                report_path = main()
            if report_path is not None:
                # Save the final numbers in the console log as well as the TXT.
                with contextlib.redirect_stdout(_TeeStream(console_stdout, stream)):
                    print_timing_summary(report_path)
    except BaseException:
        print(f"Chạy không hoàn tất; xem log chi tiết: {details}", file=sys.stderr)
        raise
