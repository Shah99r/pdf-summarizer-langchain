from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
import re

pdf_path = "22-Cells-in-Nuremberg.pdf"

converter = PdfConverter(
    artifact_dict=create_model_dict(),
    config={
        "force_ocr": True,
        "output_format": "markdown",
        "paginate_output": True,
        "page_range": list(range(29,32)),
    }
)

rendered = converter(pdf_path)
text, _, images = text_from_rendered(rendered)

pages = re.split(r'\n\n\{\d+\}\s*-+\n\n', text)
if len(pages) == 1:
    pages = re.split(r'\n\n\d+\s*-+\n\n', text)

print(f"Found {len(pages)} page chunks")
for i, page_text in enumerate(pages):
    page_text = page_text.strip()
    if not page_text:
        continue
    print(f"--- Page {30 + i} ---")
    print(page_text)
    print()