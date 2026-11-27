from pathlib import Path


IMAGE_SUFFIXES = {
    ".bmp", ".cur", ".gif", ".icns", ".ico", ".jfif", ".jpeg", ".jpg",
    ".pbm", ".pgm", ".png", ".ppm", ".tga", ".tif", ".tiff", ".wbmp",
    ".webp", ".xbm", ".xpm",
}
MARKDOWN_SUFFIXES = {".md", ".markdown"}
TEXT_SUFFIXES = {
    ".bat", ".bib", ".c", ".cfg", ".cmd", ".conf", ".cpp", ".cs",
    ".css", ".csv", ".dart", ".go", ".gradle", ".h", ".hpp", ".htm",
    ".html", ".ini", ".ipynb", ".java", ".jl", ".js", ".json", ".jsx",
    ".kt", ".log", ".lua", ".m", ".php", ".pl", ".properties", ".ps1",
    ".py", ".r", ".rb", ".rs", ".scss", ".sh", ".svelte", ".swift",
    ".tex", ".toml", ".ts", ".tsv", ".tsx", ".txt", ".vue", ".xml",
    ".yaml", ".yml",
}
TEXT_FILENAMES = {
    ".editorconfig", ".env", ".gitattributes", ".gitignore", "dockerfile",
    "license", "makefile", "readme",
}
NATIVE_SUFFIXES = {".sql", ".svg", ".xlsx"}
INTERNAL_SUFFIXES = NATIVE_SUFFIXES | IMAGE_SUFFIXES | MARKDOWN_SUFFIXES | TEXT_SUFFIXES


def can_open_internally(path: str | Path) -> bool:
    source = Path(path)
    return source.suffix.lower() in INTERNAL_SUFFIXES or source.name.lower() in TEXT_FILENAMES


def create_document(path, parent=None):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("文件不存在：" + str(path))
    if path.suffix.lower() == ".sql":
        from .sql_document import SqlDocument
        return SqlDocument(path, parent)
    if path.suffix.lower() == ".svg":
        from .svg_document import SvgDocument
        return SvgDocument(path, parent)
    if path.suffix.lower() == ".xlsx":
        from .xlsx_document import XlsxDocument
        return XlsxDocument(path, parent)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        from .image_document import ImageDocument
        return ImageDocument(path, parent)
    if path.suffix.lower() in MARKDOWN_SUFFIXES:
        from .markdown_document import MarkdownDocument
        return MarkdownDocument(path, parent)
    if path.suffix.lower() in TEXT_SUFFIXES or path.name.lower() in TEXT_FILENAMES:
        from .text_document import TextDocument
        return TextDocument(path, parent)
    raise ValueError("该文件类型的查看器尚未就绪：" + path.suffix)


def new_sql_document(parent=None):
    from .sql_document import SqlDocument
    return SqlDocument(parent=parent)
