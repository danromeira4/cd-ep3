"""Conversão do relatório em Markdown para PDF via WeasyPrint."""

import re
from pathlib import Path

import markdown
import yaml
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 2.2cm 2.0cm; @bottom-center { content: counter(page); font-size: 9pt; color: #666; } }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 17pt; border-bottom: 2px solid #2c3e50; padding-bottom: 3px; margin-top: 22px; }
h2 { font-size: 13pt; color: #2c3e50; margin-top: 16px; }
h3 { font-size: 11pt; color: #34495e; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt; }
th, td { border: 1px solid #bbb; padding: 4px 7px; text-align: left; }
th { background: #2c3e50; color: #fff; }
tr:nth-child(even) { background: #f3f5f7; }
img { max-width: 100%; display: block; margin: 8px auto; }
code { background: #f0f0f0; padding: 1px 3px; border-radius: 3px; }
.titulo { text-align: center; margin-bottom: 26px; }
.titulo h1 { border: none; font-size: 19pt; }
.titulo .sub { font-size: 12pt; color: #555; }
.titulo .autores { font-size: 10.5pt; margin-top: 12px; }
"""


def _bloco_titulo(meta: dict) -> str:
    """Monta o cabeçalho HTML de título a partir do frontmatter YAML.

    Args:
        meta (dict): Metadados extraídos do frontmatter (title, subtitle, author, date).

    Returns:
        str: HTML do bloco de título.

    Raises:
        KeyError: Se a chave obrigatória 'title' estiver ausente.
    """
    if "title" not in meta:
        raise KeyError("Frontmatter sem 'title'.")
    autores = meta.get("author", [])
    if isinstance(autores, str):
        autores = [autores]
    autores_html = "<br>".join(autores)
    return (
        '<div class="titulo">'
        f'<h1>{meta["title"]}</h1>'
        f'<div class="sub">{meta.get("subtitle", "")}</div>'
        f'<div class="autores">{autores_html}</div>'
        f'<div class="data">{meta.get("date", "")}</div>'
        "</div>"
    )


def construir_pdf(md_path: Path, pdf_path: Path) -> Path:
    """Converte um arquivo Markdown (com frontmatter YAML) em PDF.

    Args:
        md_path (Path): Caminho do arquivo Markdown de entrada.
        pdf_path (Path): Caminho do PDF de saída.

    Returns:
        Path: Caminho do PDF gerado.

    Raises:
        FileNotFoundError: Se o arquivo Markdown não existir.
    """
    md_path, pdf_path = Path(md_path), Path(pdf_path)
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown não encontrado: {md_path}")

    texto = md_path.read_text(encoding="utf-8")
    meta: dict = {}
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", texto, re.DOTALL)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        texto = m.group(2)

    corpo = markdown.markdown(
        texto, extensions=["tables", "fenced_code", "attr_list", "sane_lists"]
    )
    html = f"<html><head><meta charset='utf-8'></head><body>{_bloco_titulo(meta)}{corpo}</body></html>"
    HTML(string=html, base_url=str(md_path.parent)).write_pdf(
        pdf_path, stylesheets=[__css_tmp()]
    )
    return pdf_path


def __css_tmp():
    """Cria um objeto CSS do WeasyPrint a partir da folha de estilo embutida.

    Returns:
        weasyprint.CSS: Folha de estilo pronta para uso.

    Raises:
        ImportError: Se o WeasyPrint não estiver instalado.
    """
    from weasyprint import CSS as WeasyCSS

    return WeasyCSS(string=CSS)
