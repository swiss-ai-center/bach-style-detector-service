from common_code.config import get_settings
from common_code.logger.logger import get_logger, Logger
from common_code.service.models import Service
from common_code.service.enums import ServiceStatus
from common_code.common.enums import (
    FieldDescriptionType,
    ExecutionUnitTagName,
    ExecutionUnitTagAcronym,
)
from common_code.common.models import FieldDescription, ExecutionUnitTag
from common_code.tasks.models import TaskData
import cv2
import numpy as np

api_title = "Bach Style Detector API"
api_summary = "Detects if sheet music matches J.S. Bach's structural texture."
api_description = (
    "Calculates sheet music ink texture density to output a Bach affinity percentage."
)
version = "1.0.0"
settings = get_settings()


class MyService(Service):
    _logger: Logger

    def __init__(self):
        super().__init__(
            name="Bach Style Detector",
            slug="bach-style-detector",
            url=settings.service_url,
            summary=api_summary,
            description=api_description,
            status=ServiceStatus.AVAILABLE,
            data_in_fields=[
                FieldDescription(
                    name="sheet_music",
                    type=[
                        FieldDescriptionType.IMAGE_PNG,
                        FieldDescriptionType.IMAGE_JPEG,
                        FieldDescriptionType.APPLICATION_PDF,
                    ],
                ),
            ],
            data_out_fields=[
                FieldDescription(
                    name="analysis_result", type=[FieldDescriptionType.TEXT_PLAIN]
                ),
            ],
            tags=[
                ExecutionUnitTag(
                    name=ExecutionUnitTagName.IMAGE_PROCESSING,
                    acronym=ExecutionUnitTagAcronym.IMAGE_PROCESSING,
                ),
            ],
            has_ai=False,
            docs_url="http://localhost:9091/docs",
        )
        self._logger = get_logger(settings)

    def process(self, data):
        raw_bytes = data["sheet_music"].data
        input_type = data["sheet_music"].type

        # Check if the incoming asset is a PDF document
        if "pdf" in input_type.lower():
            from pdf2image import convert_from_bytes

            # Render page 1 of the PDF into a PIL Image at 200 DPI
            pages = convert_from_bytes(raw_bytes, dpi=200, first_page=1, last_page=1)
            # Convert the PIL image into a grayscale numpy array for OpenCV
            img = cv2.cvtColor(np.array(pages[0]), cv2.COLOR_RGB2GRAY)
        else:
            # Standard image fallback path
            img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)

        # Calculate structural ink footprint mapping
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
        dark_pixels = np.sum(binary == 255)
        density = (dark_pixels / binary.size) * 100

        # Map to 0-100% Affinity Score boundaries
        min_d, max_d = 3.0, 12.0
        clamped = max(min_d, min(density, max_d))
        affinity = ((clamped - min_d) / (max_d - min_d)) * 100

        if affinity > 75:
            analysis = "Strong Counterpoint: Matches Bach's dense polyphonic texture."
        elif affinity > 40:
            analysis = "Moderate Texture: Reminiscent of generic Baroque or dense Classical movements."
        else:
            analysis = "Sparse Texture: Highly unlikely to be Bach (resembles Pop lead sheets)."

        verdict = f"Bach Style Affinity: {affinity:.1f}%\nNotation Density: {density:.2f}%\nAnalysis: {analysis}"
        return {
            "analysis_result": TaskData(
                data=verdict.encode("utf-8"), type=FieldDescriptionType.TEXT_PLAIN
            )
        }
