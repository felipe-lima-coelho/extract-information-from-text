"""Lê texto UTF-8 e escreve triplas em JSONL UTF-8."""

import argparse
import sys
from pathlib import Path

from . import Extrator


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m extrator", description="Extrai triplas de texto em português (JSONL UTF-8).",
    )
    origem = parser.add_mutually_exclusive_group()
    origem.add_argument("--text", metavar="TEXTO", help="texto passado diretamente como argumento")
    origem.add_argument("--file", metavar="ARQUIVO", type=Path, help="caminho de um arquivo UTF-8")
    parser.epilog = "Sem opções, lê a entrada padrão em UTF-8."
    opcoes = parser.parse_args()
    try:
        if opcoes.text is not None:
            texto = opcoes.text
        elif opcoes.file is not None:
            texto = opcoes.file.read_text(encoding="utf-8-sig")
        else:
            texto = sys.stdin.buffer.read().decode("utf-8-sig")
        saida = Extrator().jsonl(texto)
        sys.stdout.buffer.write(saida.encode("utf-8"))
    except (OSError, UnicodeError, RuntimeError) as erro:
        print(f"extrator: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
