"""Canonical, versioned geometry specification and deterministic validation.

GEG-01 introduces one geometry contract shared by the Geometry Generation Agent,
the Sculta execution worker, Gmsh/OpenFOAM/CalculiX consumers and the frontend.
"""

from .spec import (
    GEOMETRY_SPEC_VERSION,
    GeometryConstraintCheck,
    GeometryDesignBasis,
    GeometryFeature,
    GeometrySpecValidationReport,
    GeometrySpecificationV1,
    GeometryUnits,
    ManufacturingConstraints,
    MaterialReference,
    derive_geometry_specification,
    expected_geometry_bbox,
    validate_geometry_spec,
)

__all__ = [
    "GEOMETRY_SPEC_VERSION",
    "GeometryConstraintCheck",
    "GeometryDesignBasis",
    "GeometryFeature",
    "GeometrySpecValidationReport",
    "GeometrySpecificationV1",
    "GeometryUnits",
    "ManufacturingConstraints",
    "MaterialReference",
    "derive_geometry_specification",
    "expected_geometry_bbox",
    "validate_geometry_spec",
]
