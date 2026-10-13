"""Execute examples; --in-process also works where kernel sockets are unavailable."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def in_process(notebook):
    from IPython.terminal.interactiveshell import TerminalInteractiveShell
    from IPython.utils.capture import capture_output

    shell = TerminalInteractiveShell.instance()
    shell.reset(new_session=True)
    shell.run_line_magic("matplotlib", "inline")
    shell.display_formatter.active_types = ["text/plain", "image/png"]
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        with capture_output() as output:
            result = shell.run_cell(cell.source, store_history=True)
        result.raise_error()
        cell.execution_count = count
        cell.outputs = []
        for name in ("stdout", "stderr"):
            value = getattr(output, name)
            if value:
                cell.outputs.append(
                    nbformat.v4.new_output("stream", name=name, text=value)
                )
        for item in output.outputs:
            cell.outputs.append(
                nbformat.v4.new_output(
                    "display_data", data=item.data, metadata=item.metadata
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-process", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "examples").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        if args.in_process:
            in_process(notebook)
        else:
            NotebookClient(
                notebook,
                timeout=120,
                kernel_name="python3",
                resources={"metadata": {"path": str(root)}},
            ).execute()
        nbformat.write(notebook, path)
        print(f"Executed {path.name}", flush=True)


if __name__ == "__main__":
    main()
