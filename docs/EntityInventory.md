# Entity inventory

Release check R003: every entity of moqui-math, the one it extends, its views, its entity rule and its seed files,
with the files that name each entity, by area. Made by `python3 -I scripts/entity-inventory.py .` from the component
directory; a count is the number of files where the name appears as a word, so it says who reads or writes an entity,
not how often.

- Entities: 96 in `entity/MathEntities.xml`, each with its package below.
- Extended: its own `Parameter`, by an `extend-entity` of the same file that adds the material and shader fields of
  the parameters of mesh cells.
- Views: 43 in `entity/MathViewEntities.xml`, each over entities of this list.
- Entity rule: `entity/MathModelData.eecas.xml`, on `MathModelData` (one owner).
- Seed: `data/MathData.xml` (types, statuses, vocabulary), `data/MathModelDefCategoryData.xml` (the catalog),
  `data/MathSecurityData.xml` (permissions and groups); the Italian texts are in mr-l10n.

The entities that no Rust code, service, script or seed names are part of the data model that users and other
components fill and query through the entity engine and the views (category theory, mesh textures, events of a path,
the runs of a trajectory point, parameter history, norm results). They are kept by decision: the data model is the
center, and an entity is never dropped because the compiler does not write it yet.

| Entity | Package | Rust code | Services and scripts | Seed data | Tests |
| --- | --- | ---: | ---: | ---: | ---: |
| ParameterDef | moqui.math | 23 | 0 | 1 | 24 |
| Parameter | moqui.math | 37 | 2 | 1 | 45 |
| ParameterLog | moqui.math | 0 | 0 | 0 | 0 |
| Vector | moqui.math | 37 | 1 | 1 | 36 |
| VectorComponent | moqui.math | 12 | 0 | 0 | 24 |
| VectorContent | moqui.math | 8 | 0 | 0 | 1 |
| Matrix | moqui.math | 38 | 1 | 1 | 41 |
| MatrixContent | moqui.math | 8 | 0 | 0 | 2 |
| MatrixComponent | moqui.math | 11 | 0 | 0 | 31 |
| Tensor | moqui.math | 46 | 1 | 1 | 35 |
| TensorContent | moqui.math | 9 | 0 | 0 | 3 |
| TensorAxis | moqui.math | 14 | 0 | 0 | 21 |
| TensorElement | moqui.math | 13 | 0 | 0 | 23 |
| TensorElementIndex | moqui.math | 7 | 0 | 0 | 6 |
| CoordinateSystem | moqui.math | 13 | 0 | 0 | 19 |
| CoordinateSystemAxis | moqui.math | 10 | 0 | 0 | 15 |
| CoordinateSystemBaseVector | moqui.math | 3 | 0 | 0 | 2 |
| CoordinateSystemMetric | moqui.math | 3 | 0 | 0 | 2 |
| Transformation | moqui.math | 53 | 1 | 1 | 57 |
| TransformationOperand | moqui.math | 16 | 0 | 0 | 46 |
| DiagonalExtraction | moqui.math | 7 | 0 | 0 | 1 |
| TensorSlice | moqui.math | 6 | 0 | 0 | 0 |
| TriangularExtraction | moqui.math | 3 | 0 | 0 | 1 |
| BandExtraction | moqui.math | 7 | 0 | 0 | 1 |
| BlockMatrixExtraction | moqui.math | 7 | 0 | 0 | 2 |
| MatrixDecomposition | moqui.math | 10 | 0 | 0 | 5 |
| TensorDecomposition | moqui.math | 6 | 0 | 0 | 1 |
| TensorDecompositionFactor | moqui.math | 5 | 0 | 0 | 1 |
| NormResult | moqui.math | 0 | 0 | 0 | 1 |
| CoordinateSystemTransformation | moqui.math | 5 | 0 | 0 | 2 |
| ApproximatedFunction | moqui.math | 9 | 1 | 0 | 10 |
| ApproximatedFunctionSample | moqui.math | 3 | 0 | 0 | 5 |
| MathModelDef | moqui.math | 15 | 5 | 1 | 55 |
| MathModelDefIdentification | moqui.math | 2 | 0 | 0 | 1 |
| MathModelDefContent | moqui.math | 6 | 0 | 1 | 9 |
| MathModelDefComposition | moqui.math | 7 | 5 | 0 | 6 |
| MathModelDefCategory | moqui.math | 1 | 3 | 1 | 1 |
| MathModelDefCategoryRollup | moqui.math | 0 | 3 | 1 | 1 |
| MathModelDefCategoryMember | moqui.math | 0 | 3 | 1 | 3 |
| MathModel | moqui.math | 18 | 1 | 0 | 92 |
| MathModelConnection | moqui.math | 1 | 1 | 0 | 6 |
| MathModelRun | moqui.math | 4 | 1 | 1 | 29 |
| MathModelEvent | moqui.math | 1 | 1 | 0 | 3 |
| MathModelPerf | moqui.math | 6 | 0 | 0 | 2 |
| MathModelData | moqui.math | 23 | 3 | 1 | 49 |
| Category | moqui.math.ct | 7 | 2 | 1 | 4 |
| CategoryObject | moqui.math.ct | 5 | 2 | 1 | 3 |
| Morphism | moqui.math.ct | 2 | 1 | 1 | 2 |
| MorphismParameterBinding | moqui.math.ct | 1 | 0 | 0 | 0 |
| MorphismComposition | moqui.math.ct | 1 | 0 | 1 | 1 |
| MorphismCompositionComponent | moqui.math.ct | 2 | 0 | 0 | 1 |
| Functor | moqui.math.ct | 2 | 0 | 0 | 1 |
| FunctorObjectMapping | moqui.math.ct | 1 | 0 | 0 | 1 |
| FunctorMorphismMapping | moqui.math.ct | 0 | 0 | 0 | 0 |
| NaturalTransformation | moqui.math.ct | 2 | 0 | 0 | 0 |
| NaturalTransformationComponent | moqui.math.ct | 0 | 0 | 0 | 0 |
| NaturalTransformationComposition | moqui.math.ct | 0 | 0 | 0 | 0 |
| MorphismEquation | moqui.math.ct | 1 | 0 | 0 | 0 |
| CategoryConstruction | moqui.math.ct | 1 | 0 | 0 | 0 |
| CategoryConstructionOperand | moqui.math.ct | 0 | 0 | 0 | 0 |
| UniversalConstruction | moqui.math.ct | 2 | 0 | 0 | 1 |
| ExponentialObject | moqui.math.ct | 0 | 0 | 0 | 0 |
| FunctorRepresentation | moqui.math.ct | 0 | 0 | 0 | 0 |
| Adjunction | moqui.math.ct | 1 | 0 | 0 | 0 |
| Monad | moqui.math.ct | 1 | 0 | 0 | 0 |
| Comonad | moqui.math.ct | 0 | 0 | 0 | 0 |
| EndofunctorAlgebra | moqui.math.ct | 0 | 0 | 0 | 0 |
| SubobjectClassifier | moqui.math.ct | 0 | 0 | 0 | 0 |
| SubobjectClassification | moqui.math.ct | 0 | 0 | 0 | 0 |
| Graph | moqui.math | 16 | 1 | 1 | 12 |
| GraphContent | moqui.math | 1 | 0 | 0 | 0 |
| GraphVertex | moqui.math | 6 | 0 | 1 | 6 |
| GraphEdge | moqui.math | 5 | 0 | 1 | 6 |
| GraphCategory | moqui.math | 0 | 0 | 0 | 0 |
| GraphVertexCategoryObject | moqui.math | 0 | 1 | 0 | 0 |
| GraphEdgeMorphism | moqui.math | 0 | 1 | 0 | 0 |
| Mesh | moqui.math | 10 | 0 | 1 | 8 |
| MeshContent | moqui.math | 1 | 0 | 0 | 0 |
| MeshQuality | moqui.math | 1 | 0 | 0 | 0 |
| MeshKCell | moqui.math | 2 | 1 | 0 | 1 |
| MeshKCellTexture | moqui.math | 0 | 0 | 0 | 0 |
| MeshKCellQuality | moqui.math | 1 | 0 | 0 | 0 |
| MeshKCellVertex | moqui.math | 0 | 0 | 0 | 1 |
| MeshKCellEdge | moqui.math | 0 | 0 | 0 | 1 |
| MeshKCellIncidence | moqui.math | 3 | 1 | 0 | 1 |
| MeshGroup | moqui.math | 8 | 0 | 0 | 5 |
| MeshGroupMember | moqui.math | 2 | 0 | 0 | 1 |
| ParametricPath | moqui.math | 2 | 0 | 0 | 4 |
| ParametricPathContent | moqui.math | 1 | 0 | 0 | 0 |
| ParametricPathPoint | moqui.math | 1 | 0 | 0 | 4 |
| ParametricPathEvent | moqui.math | 0 | 0 | 0 | 1 |
| Trajectory | moqui.math | 1 | 0 | 0 | 4 |
| TrajectoryPoint | moqui.math | 4 | 0 | 0 | 4 |
| TrajectoryPointRun | moqui.math | 0 | 0 | 0 | 2 |
| TrajectoryRun | moqui.math | 1 | 0 | 0 | 2 |
| TrajectoryStats | moqui.math | 1 | 0 | 0 | 1 |

Extended: Parameter
Views: none
No reader or writer outside the tests: ParameterLog, NormResult, FunctorMorphismMapping, NaturalTransformationComponent, NaturalTransformationComposition, CategoryConstructionOperand, ExponentialObject, FunctorRepresentation, Comonad, EndofunctorAlgebra, SubobjectClassifier, SubobjectClassification, GraphCategory, MeshKCellTexture, MeshKCellVertex, MeshKCellEdge, ParametricPathEvent, TrajectoryPointRun
