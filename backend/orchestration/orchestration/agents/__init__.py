"""Engineering agent contracts and the currently implemented Requirements Agent."""

from .aerodynamics import AerodynamicsAgent
from .geometry import GeometryAgent
from .materials import MaterialsAgent
from .optimization import OptimizationAgent
from .requirements import RequirementsAgent
from .structures import StructuresAgent
from .validation import ValidationAgent
from .specifications import ENGINEERING_AGENT_SPECS

__all__ = ["ENGINEERING_AGENT_SPECS", "AerodynamicsAgent", "GeometryAgent", "MaterialsAgent", "OptimizationAgent", "RequirementsAgent", "StructuresAgent", "ValidationAgent"]
