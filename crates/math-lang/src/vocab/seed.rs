//! Standalone XML seed vocabulary loader (`entity/MathEntities.xml` + `data/*.xml`).

use super::{EnumInfo, ParamDef, Role, TransformationInfo, UomInfo, Vocabulary};
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Default)]
pub struct SeedVocabulary {
    /// enumTypeId -> set of enumIds
    enums: HashMap<String, HashSet<String>>,
    /// TransformationType enumId (and short alias) -> TransformationInfo
    transformations: HashMap<String, TransformationInfo>,
    /// Canonical alias -> enumId (e.g. "ReLU" -> "TtTensorReLu", "LN" -> "TtLayerNorm")
    aliases: HashMap<String, String>,
    /// enumId -> Role (global defaults from TransformationOperandType)
    operand_roles: HashMap<String, Role>,
    /// (transformation_type, role_enum_id) -> overridden symbol (from EnumGroupMember.memberInfo)
    role_symbol_overrides: HashMap<(String, String), String>,
    /// TransformationType -> ParameterClass enumId
    class_for_transformation: HashMap<String, String>,
    /// ParameterClass enumId -> parent ParameterClass enumId
    class_parents: HashMap<String, String>,
    /// ParameterClass enumId -> ParamDefs
    param_defs_by_class: HashMap<String, Vec<ParamDef>>,
    /// enumId -> enumeration record (every type)
    enum_infos: HashMap<String, EnumInfo>,
    /// enumTypeId -> enumIds in seed order
    enum_order: HashMap<String, Vec<String>>,
    /// Uom abbreviation -> Uom
    uoms: HashMap<String, UomInfo>,
    /// parameterDefId -> ParamDef
    param_defs_by_id: HashMap<String, ParamDef>,
    /// The component's `<method-engine>` table (`MoquiConf.xml`): solving method -> engine
    default_method: Option<String>,
    method_engines: HashMap<String, String>,
}

impl SeedVocabulary {
    /// Apply the same effective dispatch table used by the running server.
    pub fn configure_methods(&mut self, default: &str, table: &[(String, String)]) {
        self.default_method = Some(default.to_string());
        self.method_engines = table.iter().rev().cloned().collect();
    }

    /// Loads all XML entity seed-data and `data/*.xml` from a `moqui-math` component directory.
    pub fn load_from_component_dir(component_dir: &Path) -> Result<Self, String> {
        let rows = seed_rows(component_dir)?;
        let mut vocab = Self::from_rows(rows.iter().map(|(e, a)| (e.as_str(), a)));
        let conf = component_dir.join("MoquiConf.xml");
        if conf.exists() {
            for (name, attrs) in xml_rows(&conf)? {
                match name.as_str() {
                    "moqui-math" => vocab.default_method = attrs.get("default-method").cloned(),
                    "method-engine" => {
                        if let (Some(m), Some(e)) = (attrs.get("method"), attrs.get("engine")) {
                            vocab.method_engines.insert(m.clone(), e.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(vocab)
    }

    /// The vocabulary of records given as (entity name, fields), in this order: `moqui.basic.Enumeration`,
    /// `moqui.basic.EnumGroupMember`, `moqui.math.ParameterDef` and `moqui.basic.Uom` rows are read, the others are
    /// skipped (Language.md 8.0). The order decides the order of the enumerations of a type and, between two units of
    /// the same abbreviation, which one is meant. The seed files give their rows through [`seed_rows`]; the server gives
    /// the rows of the database.
    pub fn from_rows<'a>(rows: impl IntoIterator<Item = (&'a str, &'a HashMap<String, String>)>) -> Self {
        let mut vocab = Self::default();
        vocab.register_builtin_aliases();
        for (entity, attrs) in rows {
            match entity {
                "moqui.basic.Enumeration" => vocab.ingest_enum(attrs),
                "moqui.basic.EnumGroupMember" => vocab.ingest_enum_group_member(attrs),
                "moqui.math.ParameterDef" => vocab.ingest_param_def(attrs),
                "moqui.basic.Uom" => vocab.ingest_uom(attrs),
                _ => {}
            }
        }
        vocab.inherit_class_parameters();
        vocab
    }

    /// Everything the vocabulary holds, as a text that does not depend on the order of its maps but keeps the order of
    /// the enumerations of each type: two vocabularies with the same text answer every question the same.
    pub fn canonical(&self) -> String {
        fn sorted<K: Ord + std::fmt::Debug, V: std::fmt::Debug>(m: impl IntoIterator<Item = (K, V)>) -> String {
            let mut v: Vec<(K, V)> = m.into_iter().collect();
            v.sort_by(|a, b| a.0.cmp(&b.0));
            format!("{v:?}")
        }
        // a number however it is spelt: the database gives `1.0E-8` for the `1e-8` of a file
        let def = |d: &ParamDef| {
            let mut d = d.clone();
            if let Some(v) = d.default_value.as_deref().and_then(|v| v.trim().parse::<f64>().ok()) {
                d.default_value = Some(format!("{v:e}"));
            }
            format!("{d:?}")
        };
        let mut by_class: Vec<(&String, Vec<String>)> =
            self.param_defs_by_class.iter().map(|(c, defs)| (c, defs.iter().map(def).collect())).collect();
        by_class.sort();
        [
            sorted(self.enum_order.iter()),
            sorted(self.enum_infos.iter()),
            sorted(self.transformations.iter()),
            sorted(self.aliases.iter()),
            sorted(self.operand_roles.iter()),
            sorted(self.role_symbol_overrides.iter()),
            sorted(self.class_for_transformation.iter()),
            sorted(self.class_parents.iter()),
            format!("{by_class:?}"),
            sorted(self.uoms.iter()),
            sorted(self.param_defs_by_id.iter().map(|(k, d)| (k, def(d)))),
            format!("{:?}", self.default_method),
            sorted(self.method_engines.iter()),
        ]
        .join("\n")
    }

    fn register_builtin_aliases(&mut self) {
        let pairs = [
            ("ReLU", "TtTensorReLu"),
            ("GELU", "TtTensorGelu"),
            ("SiLU", "TtTensorSilu"),
            ("ELU", "TtTensorElu"),
            ("LeakyReLU", "TtTensorLeakyReLu"),
            ("σ", "TtTensorSigmoid"),
            ("sigmoid", "TtTensorSigmoid"),
            ("tanh", "TtTensorTanh"),
            ("softmax", "TtTensorSoftmax"),
            ("log_softmax", "TtTensorLogSoftmax"),
            ("real", "TtTensorReal"),
            ("imag", "TtTensorImag"),
            ("abs", "TtTensorAbs"),
            ("Re", "TtTensorReal"),
            ("Im", "TtTensorImag"),
            ("arg", "TtTensorArg"),
            ("conj", "TtTensorConj"),
            ("adjoint", "TtMatrixAdjoint"),
            ("exp", "TtTensorExp"),
            ("log", "TtTensorLog"),
            ("LN", "TtLayerNorm"),
            ("LayerNorm", "TtLayerNorm"),
            ("RMSNorm", "TtRMSNorm"),
            ("BatchNorm", "TtBatchNorm"),
            ("GroupNorm", "TtGroupNorm"),
            ("batch_norm", "TtBatchNorm"),
            ("group_norm", "TtGroupNorm"),
            ("InstanceNorm", "TtInstanceNorm"),
            ("instance_norm", "TtInstanceNorm"),
            ("interpolate", "TtUpsample"),
            ("grid_sample", "TtGridSample"),
            ("unfold", "TtUnfold"),
            ("fold", "TtFold"),
            ("embedding_bag", "TtEmbeddingBag"),
            ("cdist", "TtCdist"),
            ("pdist", "TtPdist"),
            ("tree", "TtDecisionTree"),
            ("forest", "TtRandomForest"),
            ("predict", "TtTreePredict"),
            ("predict_proba", "TtTreeProbability"),
            ("kmeans", "TtKMeans"),
            ("boost", "TtGradientBoosting"),
            ("anova2", "TtTwoWayAnova"),
            ("tukey_interval", "TtTukeyInterval"),
            ("importance", "TtTreeImportance"),
            ("t_test", "TtTTest"),
            ("anova", "TtAnova"),
            ("levene", "TtLevene"),
            ("kruskal", "TtKruskalWallis"),
            ("mann_whitney", "TtMannWhitney"),
            ("wilcoxon", "TtWilcoxon"),
            ("ks_test", "TtKolmogorovSmirnov"),
            ("chi2_test", "TtChiSquareTest"),
            ("fisher_exact", "TtFisherExact"),
            ("shapiro", "TtShapiroWilk"),
            ("jarque_bera", "TtJarqueBera"),
            ("normal_test", "TtNormalTest"),
            ("corr_test", "TtCorrelationTest"),
            ("tukey", "TtTukey"),
            ("p_adjust", "TtPValueAdjust"),
            ("interp", "TtSampledValue"),
            ("integrate", "TtSampledIntegral"),
            ("differentiate", "TtSampledDerivative"),
            ("smooth", "TtSampledSmooth"),
            ("Dropout", "TtDropout"),
            ("dropout", "TtDropout"),
            ("mse_loss", "TtLossMse"),
            ("MSE", "TtLossMse"),
            ("l1_loss", "TtLossL1"),
            ("MAE", "TtLossL1"),
            ("cross_entropy", "TtLossCrossEntropy"),
            ("binary_cross_entropy_with_logits", "TtLossBceWithLogits"),
            ("bce_with_logits", "TtLossBceWithLogits"),
            ("Embedding", "TtEmbedding"),
            ("Attention", "TtScaledDotProductAttention"),
            ("MHA", "TtMultiHeadAttention"),
            ("PE", "TtPositionalEncoding"),
            ("RoPE", "TtRotaryEmbedding"),
            ("reshape", "TtTensorReshape"),
            ("permute", "TtTensorPermute"),
            ("GaussianBlur", "TtGaussianBlur"),
            ("Sobel", "TtSobel"),
            ("Sobel_x", "TtSobel"),
            ("Sobel_y", "TtSobel"),
            ("Canny", "TtCanny"),
            ("filter2D", "TtFilter2D"),
            ("svd", "TtSvd"),
            ("qr", "TtQrDecomp"),
            ("lu", "TtLuDecomp"),
            ("chol", "TtCholeskyDecomp"),
            ("ldl", "TtLDLDecomp"),
            ("eig", "TtEigenvalueDecomp"),
            ("eigh", "TtEigh"),
            ("schur", "TtSchurDecomp"),
            ("hess", "TtHessenbergDecomp"),
            ("polar", "TtPolarDecomp"),
            ("tucker", "TtTensorDecomp"),
            ("diag", "TtDiagExtract"),
            ("triu", "TtMatrixUpperTriang"),
            ("band", "TtMatrixBandExtract"),
            ("tr", "TtMatrixTrace"),
            ("trace", "TtMatrixTrace"),
            ("det", "TtMatrixDeterminant"),
            ("cross", "TtVectorCross"),
            ("factorial", "TtFactorial"),
            ("cos", "TtTensorCos"),
            ("sin", "TtTensorSin"),
            ("cumulative", "TtCumulative"),
            ("all_different", "TtAllDifferent"),
            ("disjunctive", "TtDisjunctive"),
            // phase 3, 2-bis c: reductions and sorting (Language.md 8.4)
            ("sum", "TtTensorSum"),
            ("mean", "TtTensorMean"),
            ("prod", "TtTensorProd"),
            ("var", "TtTensorVar"),
            ("quantile", "TtTensorQuantile"),
            ("median", "TtTensorQuantile"),
            ("moment", "TtTensorMoment"),
            ("cov", "TtCovariance"),
            ("corr", "TtCorrelation"),
            ("histogram", "TtHistogram"),
            ("windows", "TtTensorWindows"),
            ("qrp", "TtQrPivotDecomp"),
            ("ldlp", "TtLDLPivotDecomp"),
            ("rank", "TtMatrixRank"),
            ("cond", "TtMatrixCondition"),
            ("eigvals", "TtEigenvalues"),
            ("eigvecs", "TtEigenvectors"),
            ("expm", "TtMatrixExp"),
            ("fft", "TtFourier"),
            ("ifft", "TtInverseFourier"),
            ("rfft", "TtRealFourier"),
            ("irfft", "TtInverseRealFourier"),
            ("frequencies", "TtFrequencies"),
            ("taper", "TtTaper"),
            ("psd", "TtPowerSpectrum"),
            ("convolve", "TtConvolution"),
            ("autocorr", "TtAutocorrelation"),
            ("butter", "TtButterworth"),
            ("cheby1", "TtChebyshev1"),
            ("firwin", "TtFirDesign"),
            ("filter", "TtFilterOnce"),
            ("filtfilt", "TtFilterBothWays"),
            ("freqz", "TtFilterResponse"),
            ("pdf", "TtProbabilityDensity"),
            ("cdf", "TtCumulativeProbability"),
            ("icdf", "TtInverseProbability"),
            ("random", "TtRandom"),
            ("amax", "TtTensorMax"),
            ("amin", "TtTensorMin"),
            ("argmax", "TtTensorArgMax"),
            ("argmin", "TtTensorArgMin"),
            ("any", "TtTensorAny"),
            ("cumsum", "TtTensorCumSum"),
            ("cat", "TtTensorConcat"),
            ("squeeze", "TtTensorSqueeze"),
            ("unsqueeze", "TtTensorUnsqueeze"),
            ("expand", "TtTensorExpand"),
            ("repeat", "TtTensorRepeat"),
            ("flip", "TtTensorFlip"),
            ("pad", "TtTensorPad"),
            ("reflection_pad", "TtTensorReflectionPad"),
            ("replication_pad", "TtTensorReplicationPad"),
            ("circular_pad", "TtTensorCircularPad"),
            ("conv1d", "TtConv1d"),
            ("conv2d", "TtConv2d"),
            ("conv3d", "TtConv3d"),
            ("conv_transpose1d", "TtConvTranspose1d"),
            ("conv_transpose2d", "TtConvTranspose2d"),
            ("conv_transpose3d", "TtConvTranspose3d"),
            ("lstm", "TtLstm"),
            ("gru", "TtGru"),
            ("gumbel_softmax", "TtGumbelSoftmax"),
            ("gated_delta_net", "TtGatedDeltaNet"),
            ("max_pool1d", "TtMaxPool1d"),
            ("max_pool2d", "TtMaxPool2d"),
            ("max_pool3d", "TtMaxPool3d"),
            ("avg_pool1d", "TtAvgPool1d"),
            ("avg_pool2d", "TtAvgPool2d"),
            ("avg_pool3d", "TtAvgPool3d"),
            ("adaptive_avg_pool1d", "TtAdaptiveAvgPool1d"),
            ("adaptive_avg_pool2d", "TtAdaptiveAvgPool2d"),
            ("adaptive_avg_pool3d", "TtAdaptiveAvgPool3d"),
            ("adaptive_max_pool1d", "TtAdaptiveMaxPool1d"),
            ("adaptive_max_pool2d", "TtAdaptiveMaxPool2d"),
            ("adaptive_max_pool3d", "TtAdaptiveMaxPool3d"),
            ("gather", "TtTensorGather"),
            ("index_select", "TtTensorIndexSelect"),
            ("scatter", "TtTensorScatter"),
            ("scatter_add", "TtTensorScatterAdd"),
            ("scatter_reduce", "TtTensorScatterReduce"),
            ("index_add", "TtTensorIndexAdd"),
            ("index_copy", "TtTensorIndexCopy"),
            ("index_fill", "TtTensorIndexFill"),
            ("index_put", "TtTensorIndexPut"),
            ("select_scatter", "TtTensorSelectScatter"),
            ("slice_scatter", "TtTensorSliceScatter"),
            ("diagonal_scatter", "TtTensorDiagonalScatter"),
            ("nonzero", "TtTensorNonzero"),
            ("sort", "TtTensorSort"),
            ("topk", "TtTensorTopK"),
            // phase 3, 2-bis a: element-wise functions (Language.md 8.4)
            ("tan", "TtTensorTan"),
            ("sinh", "TtTensorSinh"),
            ("cosh", "TtTensorCosh"),
            ("acos", "TtTensorAcos"),
            ("arccos", "TtTensorAcos"),
            ("asin", "TtTensorAsin"),
            ("arcsin", "TtTensorAsin"),
            ("atan", "TtTensorAtan"),
            ("arctan", "TtTensorAtan"),
            ("acosh", "TtTensorAcosh"),
            ("arcosh", "TtTensorAcosh"),
            ("asinh", "TtTensorAsinh"),
            ("arsinh", "TtTensorAsinh"),
            ("atanh", "TtTensorAtanh"),
            ("artanh", "TtTensorAtanh"),
            ("erf", "TtTensorErf"),
            ("expm1", "TtTensorExpm1"),
            ("log1p", "TtTensorLog1p"),
            ("log2", "TtTensorLog2"),
            ("log10", "TtTensorLog10"),
            // as a book writes them (Language.md 2.5)
            ("ln", "TtTensorLog"),
            ("log_2", "TtTensorLog2"),
            ("log₂", "TtTensorLog2"),
            ("lg", "TtTensorLog10"),
            ("log_10", "TtTensorLog10"),
            ("log₁₀", "TtTensorLog10"),
            ("ceil", "TtTensorCeil"),
            ("floor", "TtTensorFloor"),
            ("trunc", "TtTensorTrunc"),
            ("round", "TtTensorRound"),
            ("sign", "TtTensorSign"),
            ("sgn", "TtTensorSign"),
            ("reciprocal", "TtTensorReciprocal"),
            ("rsqrt", "TtTensorRsqrt"),
            ("clamp", "TtTensorClamp"),
            ("hardtanh", "TtTensorHardTanh"),
            ("elu", "TtTensorElu"),
            ("leaky_relu", "TtTensorLeakyReLu"),
            ("SELU", "TtTensorSelu"),
            ("selu", "TtTensorSelu"),
            ("Mish", "TtTensorMish"),
            ("mish", "TtTensorMish"),
            ("hard_sigmoid", "TtTensorHardSigmoid"),
            ("hardsigmoid", "TtTensorHardSigmoid"),
            ("PReLU", "TtTensorPRelu"),
            ("prelu", "TtTensorPRelu"),
            ("swiglu", "TtTensorSwiGlu"),
            ("logsumexp", "TtTensorLogSumExp"),
            ("argsort", "TtTensorArgSort"),
            ("stack", "TtTensorStack"),
            ("roll", "TtTensorRoll"),
            ("one_hot", "TtTensorOneHot"),
            ("nll_loss", "TtLossNll"),
            ("huber_loss", "TtLossHuber"),
            ("full", "TtTensorFull"),
            ("zeros", "TtTensorFull"),
            ("ones", "TtTensorFull"),
            ("arange", "TtTensorArange"),
            ("meshgrid", "TtTensorMeshgrid"),
            ("to_dtype", "TtTensorToDtype"),
            ("atan2", "TtTensorAtan2"),
            ("fmod", "TtTensorFmod"),
            ("remainder", "TtTensorRemainder"),
            ("maximum", "TtTensorMaximum"),
            ("minimum", "TtTensorMinimum"),
            // phase 3, 2-bis b: booleans (Language.md 8.4)
            ("where", "TtTensorWhere"),
            ("isnan", "TtTensorIsNan"),
            ("isinf", "TtTensorIsInf"),
            ("𝟙", "TtTensorIndicator"),
            ("ind", "TtTensorIndicator"),
            ("xor", "TtTensorLogicalXor"),
            ("logical_and", "TtTensorLogicalAnd"),
            ("logical_or", "TtTensorLogicalOr"),
            ("logical_not", "TtTensorLogicalNot"),
            ("logical_xor", "TtTensorLogicalXor"),
            ("bitwise_and", "TtTensorBitwiseAnd"),
            ("bitwise_or", "TtTensorBitwiseOr"),
            ("bitwise_xor", "TtTensorBitwiseXor"),
            ("bitwise_not", "TtTensorBitwiseNot"),
        ];
        for (alias, enum_id) in pairs {
            self.aliases.insert(alias.to_string(), enum_id.to_string());
        }
    }

    fn ingest_enum(&mut self, attrs: &HashMap<String, String>) {
        let Some(enum_id) = attrs.get("enumId").cloned() else {
            return;
        };
        let Some(enum_type_id) = attrs.get("enumTypeId").cloned() else {
            return;
        };
        if self
            .enums
            .entry(enum_type_id.clone())
            .or_default()
            .insert(enum_id.clone())
        {
            self.enum_order
                .entry(enum_type_id.clone())
                .or_default()
                .push(enum_id.clone());
        }
        self.enum_infos.insert(
            enum_id.clone(),
            EnumInfo {
                enum_id: enum_id.clone(),
                enum_type_id: enum_type_id.clone(),
                enum_code: attrs.get("enumCode").cloned(),
                description: attrs.get("description").cloned(),
                parent_enum_id: attrs.get("parentEnumId").cloned(),
                option_value: attrs.get("optionValue").cloned(),
            },
        );

        match enum_type_id.as_str() {
            "TransformationType" => {
                let info = TransformationInfo {
                    enum_id: enum_id.clone(),
                    description: attrs.get("description").cloned().unwrap_or_default(),
                    parent_enum_id: attrs.get("parentEnumId").cloned(),
                };
                if let Some(stripped) = enum_id.strip_prefix("Tt") {
                    self.aliases
                        .entry(stripped.to_string())
                        .or_insert_with(|| enum_id.clone());
                }
                self.transformations.insert(enum_id, info);
            }
            "TransformationOperandType" => {
                let enum_code = attrs.get("enumCode").cloned().unwrap_or_default();
                let symbol = attrs.get("optionValue").cloned().unwrap_or_else(|| enum_code.clone());
                if !enum_code.is_empty() || !symbol.is_empty() {
                    self.operand_roles.insert(
                        enum_id.clone(),
                        Role {
                            enum_id,
                            enum_code,
                            symbol,
                        },
                    );
                }
            }
            "ParameterClass" => {
                if let Some(parent) = attrs.get("parentEnumId") {
                    self.class_parents.insert(enum_id.clone(), parent.clone());
                }
                if attrs.get("relatedEnumTypeId").map(|s| s.as_str()) == Some("TransformationType")
                    && let Some(tt) = attrs.get("relatedEnumId")
                {
                    self.class_for_transformation.insert(tt.clone(), enum_id);
                }
            }
            _ => {}
        }
    }

    fn ingest_enum_group_member(&mut self, attrs: &HashMap<String, String>) {
        if let (Some(group), Some(role_id), Some(info)) = (
            attrs.get("enumGroupEnumId"),
            attrs.get("enumId"),
            attrs.get("memberInfo"),
        ) {
            self.role_symbol_overrides
                .insert((group.clone(), role_id.clone()), info.clone());
        }
    }

    fn ingest_uom(&mut self, attrs: &HashMap<String, String>) {
        if let (Some(id), Some(t), Some(a)) = (
            attrs.get("uomId"),
            attrs.get("uomTypeEnumId"),
            attrs.get("abbreviation"),
        ) {
            self.uoms.entry(a.clone()).or_insert_with(|| UomInfo {
                uom_id: id.clone(),
                uom_type_enum_id: t.clone(),
                abbreviation: a.clone(),
            });
        }
    }

    fn ingest_param_def(&mut self, attrs: &HashMap<String, String>) {
        let Some(id) = attrs.get("parameterDefId").cloned() else {
            return;
        };
        let Some(code) = attrs.get("parameterCode").cloned() else {
            return;
        };
        let class_id = attrs
            .get("classEnumId")
            .cloned()
            .unwrap_or_else(|| "_GLOBAL_".to_string());
        let def = ParamDef {
            parameter_def_id: id,
            code,
            param_type_enum_id: attrs
                .get("parameterTypeEnumId")
                .cloned()
                .unwrap_or_else(|| "PtNumberDecimal".to_string()),
            default_value: attrs
                .get("defaultValue")
                .or_else(|| attrs.get("defaultTextValue"))
                .cloned(),
            min_value: attrs.get("minValue").and_then(|s| s.parse().ok()),
            max_value: attrs.get("maxValue").and_then(|s| s.parse().ok()),
            class_enum_id: attrs.get("classEnumId").cloned(),
            default_enum_id: attrs.get("defaultEnumId").cloned(),
        };
        self.param_defs_by_id.insert(def.parameter_def_id.clone(), def.clone());
        self.param_defs_by_class.entry(class_id).or_default().push(def);
    }
}

/// The vocabulary rows of the seed of a `moqui-math` component directory, in the order the vocabulary reads them: the
/// seed-data of `entity/MathEntities.xml`, the framework's `entity/BasicEntities.xml` and `data/UnitData.xml` (the
/// UomType enumerations and the units, Language.md 8.3), then `data/*.xml` by file name. Only the four entities of
/// [`SeedVocabulary::from_rows`] are kept.
pub fn seed_rows(component_dir: &Path) -> Result<Vec<(String, HashMap<String, String>)>, String> {
    let mut rows = Vec::new();
    let keep = |r: &(String, HashMap<String, String>)| VOCABULARY_ENTITIES.contains(&r.0.as_str());
    rows.extend(xml_rows(&component_dir.join("entity/MathEntities.xml"))?.into_iter().filter(keep));
    rows.extend(framework_rows(component_dir)?);
    let mut files = Vec::new();
    let data_dir = component_dir.join("data");
    if data_dir.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(&data_dir)
            .map_err(|e| format!("read {}: {e}", data_dir.display()))?
            .filter_map(|r| r.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("xml"))
            .collect();
        entries.sort();
        files.extend(entries);
    }
    for path in files.iter().filter(|p| p.exists()) {
        rows.extend(xml_rows(path)?.into_iter().filter(keep));
    }
    Ok(rows)
}

/// The framework's files that the vocabulary reads, relative to `runtime/components/base/framework`.
const FRAMEWORK_FILES: [&str; 2] = ["entity/BasicEntities.xml", "data/UnitData.xml"];

/// Their vocabulary rows, copied in meta/FrameworkVocabulary.xml (CC0 1.0, as MR Moqui) so that the language works
/// without an MR Moqui checkout; the test `the_framework_vocabulary_is_the_framework_s` compares the copy with them.
const FRAMEWORK_VOCABULARY: &str = include_str!("../../meta/FrameworkVocabulary.xml");

/// The vocabulary rows of the framework: its files when the component is in an MR Moqui checkout, else the copy.
fn framework_rows(component_dir: &Path) -> Result<Vec<(String, HashMap<String, String>)>, String> {
    let framework = component_dir.join("../../base/framework");
    let keep = |r: &(String, HashMap<String, String>)| VOCABULARY_ENTITIES.contains(&r.0.as_str());
    if FRAMEWORK_FILES.iter().all(|f| framework.join(f).exists()) {
        let mut rows = Vec::new();
        for f in FRAMEWORK_FILES {
            rows.extend(xml_rows(&framework.join(f))?.into_iter().filter(keep));
        }
        Ok(rows)
    } else {
        Ok(xml_rows_of(FRAMEWORK_VOCABULARY, "meta/FrameworkVocabulary.xml")?.into_iter().filter(keep).collect())
    }
}

/// The entities the vocabulary is made of.
pub const VOCABULARY_ENTITIES: [&str; 4] =
    ["moqui.basic.Enumeration", "moqui.basic.EnumGroupMember", "moqui.math.ParameterDef", "moqui.basic.Uom"];

/// Every element of an XML file with its attributes, in document order.
fn xml_rows(path: &Path) -> Result<Vec<(String, HashMap<String, String>)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    xml_rows_of(&text, &path.display().to_string())
}

/// Every element of an XML text with its attributes, in document order; `name` names the text in an error.
fn xml_rows_of(text: &str, name: &str) -> Result<Vec<(String, HashMap<String, String>)>, String> {
    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut rows = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(e)) | Ok(Event::Start(e)) => {
                let name = e.name().as_ref().to_string();
                let mut attrs: HashMap<String, String> = HashMap::new();
                for attr in e.attributes().flatten() {
                    let k = attr.key.as_ref().to_string();
                    let v = attr
                        .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                        .map(|s| s.into_owned())
                        .unwrap_or_default();
                    attrs.insert(k, v);
                }
                rows.push((name, attrs));
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("XML parse error in {name}: {e}")),
            _ => {}
        }
        buf.clear();
    }
    Ok(rows)
}

impl SeedVocabulary {
    /// A class takes the parameters of its ancestors below `PcOperation` too (MathData.xml: `PcReduction` holds
    /// `dim` and `keepdim` for sum, mean, max, …), its own first.
    fn inherit_class_parameters(&mut self) {
        let classes: Vec<String> = self.class_for_transformation.values().cloned().collect();
        for class in classes {
            let mut inherited = Vec::new();
            let mut at = self.class_parents.get(&class).cloned();
            while let Some(parent) = at {
                if parent == "PcOperation" {
                    break;
                }
                inherited.extend(self.param_defs_by_class.get(&parent).cloned().unwrap_or_default());
                at = self.class_parents.get(&parent).cloned();
            }
            if !inherited.is_empty() {
                let own = self.param_defs_by_class.entry(class).or_default();
                for def in inherited {
                    if !own.iter().any(|d| d.code == def.code) {
                        own.push(def);
                    }
                }
            }
        }
    }

    /// The numeric defaults of the seed's `ParameterDef`s, by id (ADR 0007).
    /// The `defaultEnumId` of each `PtEnumeration` setting by id (Language.md 8.6).
    pub fn parameter_choices(&self) -> HashMap<String, String> {
        let mut out: HashMap<String, String> = self
            .param_defs_by_id
            .iter()
            .filter_map(|(id, d)| Some((id.clone(), d.default_enum_id.clone()?)))
            .collect();
        for e in self.enums_of_type("MathModelSolvingMethod") {
            if let Some(opt) = &e.option_value {
                out.insert(format!("method.optionValue.{}", e.enum_id), opt.clone());
            }
        }
        out
    }

    pub fn parameter_defaults(&self) -> HashMap<String, f64> {
        self.param_defs_by_id
            .iter()
            .filter_map(|(id, d)| Some((id.clone(), d.default_value.as_ref()?.trim().parse().ok()?)))
            .collect()
    }
}

impl Vocabulary for SeedVocabulary {
    fn enum_info(&self, enum_id: &str) -> Option<&EnumInfo> {
        self.enum_infos.get(enum_id)
    }

    fn enums_of_type(&self, enum_type_id: &str) -> Vec<&EnumInfo> {
        self.enum_order
            .get(enum_type_id)
            .map(|ids| ids.iter().filter_map(|id| self.enum_infos.get(id)).collect())
            .unwrap_or_default()
    }

    fn uom_by_abbreviation(&self, abbreviation: &str) -> Option<&UomInfo> {
        self.uoms.get(abbreviation)
    }

    fn parameter_def(&self, parameter_def_id: &str) -> Option<&ParamDef> {
        self.param_defs_by_id.get(parameter_def_id)
    }

    fn default_method(&self) -> Option<&str> {
        self.default_method.as_deref()
    }

    fn engine_of_method(&self, method: &str) -> Option<&str> {
        self.method_engines.get(method).map(String::as_str)
    }

    fn engine_trains(&self, engine: &str) -> bool {
        self.method_engines.iter().any(|(method, e)| {
            e == engine
                && self
                    .enum_info(method)
                    .is_some_and(|m| m.option_value.as_deref() == Some("training"))
        })
    }

    fn transformation(&self, name: &str) -> Option<&TransformationInfo> {
        if let Some(info) = self.transformations.get(name) {
            return Some(info);
        }
        let target = self.aliases.get(name)?;
        self.transformations.get(target)
    }

    fn roles(&self, transformation_type: &str) -> Vec<Role> {
        let mut out: Vec<Role> = self
            .operand_roles
            .values()
            .cloned()
            .map(|mut r| {
                if let Some(sym) = self
                    .role_symbol_overrides
                    .get(&(transformation_type.to_string(), r.enum_id.clone()))
                {
                    r.symbol = sym.clone();
                }
                r
            })
            .collect();
        out.sort_by(|a, b| a.enum_id.cmp(&b.enum_id));
        out
    }

    fn parameter_defs(&self, class_enum_id: &str) -> &[ParamDef] {
        let key = self
            .class_for_transformation
            .get(class_enum_id)
            .map(|s| s.as_str())
            .unwrap_or(class_enum_id);
        self.param_defs_by_class.get(key).map(|v| v.as_slice()).unwrap_or(&[])
    }

    fn enum_exists(&self, enum_type_id: &str, enum_id: &str) -> bool {
        self.enums.get(enum_type_id).is_some_and(|set| set.contains(enum_id))
    }

    fn suggest_transformations(&self, name: &str, k: usize) -> Vec<String> {
        let mut candidates: Vec<(usize, String)> = self
            .aliases
            .keys()
            .chain(self.transformations.keys())
            .map(|cand| (levenshtein(name, cand), cand.clone()))
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        candidates.dedup_by(|a, b| a.1 == b.1);
        candidates.into_iter().take(k).map(|(_, s)| s).collect()
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut dp: Vec<usize> = (0..=b.len()).collect();
    for (i, &ca) in a.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let temp = dp[j + 1];
            dp[j + 1] = if ca == cb {
                prev
            } else {
                1 + prev.min(dp[j]).min(dp[j + 1])
            };
            prev = temp;
        }
    }
    dp[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn component_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    #[test]
    fn seed_vocab_loads_catalog_and_role_overrides() {
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        assert!(vocab.transformation("ReLU").is_some());
        assert!(vocab.transformation("LN").is_some());
        assert!(vocab.transformation("MHA").is_some());
        assert!(vocab.transformation("filter2D").is_some());
        assert!(vocab.enum_exists("TensorAxisPurpose", "TapIndexSet"));
        assert!(vocab.enum_exists("MathModelSolvingMethod", "MmsmFaer"));

        let ln_roles = vocab.roles("TtLayerNorm");
        let gamma = ln_roles.iter().find(|r| r.enum_id == "TotKernelTensor").unwrap();
        let beta = ln_roles.iter().find(|r| r.enum_id == "TotBiasTensor").unwrap();
        assert_eq!(gamma.symbol, "γ");
        assert_eq!(beta.symbol, "β");

        let lin_roles = vocab.roles("TtLinear");
        let w = lin_roles.iter().find(|r| r.enum_id == "TotKernelTensor").unwrap();
        assert_eq!(w.symbol, "W");
    }

    #[test]
    fn unknown_transformation_suggests_top_three() {
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        let sugg = vocab.suggest_transformations("LayrNorm", 3);
        assert_eq!(sugg.len(), 3);
        assert!(sugg.iter().any(|s| s == "LayerNorm"));
    }

    #[test]
    fn no_duplicate_enum_with_conflicting_parent() {
        let dir = component_dir();
        let mut seen: HashMap<String, Option<String>> = HashMap::new();
        let mut files = vec![dir.join("entity/MathEntities.xml")];
        if let Ok(rd) = fs::read_dir(dir.join("data")) {
            for e in rd.flatten() {
                if e.path().extension().and_then(|s| s.to_str()) == Some("xml") {
                    files.push(e.path());
                }
            }
        }
        for path in files {
            let text = fs::read_to_string(&path).unwrap();
            let mut reader = Reader::from_str(&text);
            let mut buf = Vec::new();
            loop {
                match reader.read_event_into(&mut buf) {
                    Ok(Event::Empty(e)) | Ok(Event::Start(e)) if e.name().as_ref() == "moqui.basic.Enumeration" => {
                        let mut id = None;
                        let mut parent = None;
                        for a in e.attributes().flatten() {
                            match a.key.as_ref() {
                                "enumId" => {
                                    id = Some(
                                        a.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                            .unwrap()
                                            .into_owned(),
                                    );
                                }
                                "parentEnumId" => {
                                    parent = Some(
                                        a.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                            .unwrap()
                                            .into_owned(),
                                    );
                                }
                                _ => {}
                            }
                        }
                        if let Some(id) = id {
                            if let Some(prev) = seen.get(&id) {
                                assert_eq!(
                                    prev,
                                    &parent,
                                    "enumId {id} declared twice with different parentEnumId in {}",
                                    path.display()
                                );
                            } else {
                                seen.insert(id, parent);
                            }
                        }
                    }
                    Ok(Event::Eof) => break,
                    Err(e) => panic!("XML error in {}: {e}", path.display()),
                    _ => {}
                }
                buf.clear();
            }
        }
    }
}

#[cfg(test)]
mod framework_copy_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn sorted(rows: Vec<(String, HashMap<String, String>)>) -> Vec<(String, BTreeMap<String, String>)> {
        rows.into_iter().map(|(e, a)| (e, a.into_iter().collect())).collect()
    }

    fn escape(v: &str) -> String {
        v.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
    }

    /// meta/FrameworkVocabulary.xml holds the vocabulary rows of the framework's files, in their order. When the
    /// framework is there, they must be the same; `MATH_LANG_BLESS=1` writes them again.
    #[test]
    fn the_framework_vocabulary_is_the_framework_s() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let framework = dir.join("../../../../base/framework");
        if !FRAMEWORK_FILES.iter().all(|f| framework.join(f).exists()) {
            eprintln!("no framework at {}: the copy is not compared", framework.display());
            return;
        }
        let keep = |r: &(String, HashMap<String, String>)| VOCABULARY_ENTITIES.contains(&r.0.as_str());
        let mut original = Vec::new();
        for f in FRAMEWORK_FILES {
            original.extend(xml_rows(&framework.join(f)).unwrap().into_iter().filter(keep));
        }
        let original = sorted(original);
        if std::env::var_os("MATH_LANG_BLESS").is_some() {
            let mut out = String::from(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- The rows of moqui.basic.Enumeration, EnumGroupMember and Uom that the moqui-math vocabulary reads\n     from the framework's entity/BasicEntities.xml and data/UnitData.xml (CC0 1.0, as MR Moqui), in their order, so that\n     the language works without an MR Moqui checkout. Do not edit: the test the_framework_vocabulary_is_the_framework_s\n     compares them with the framework's files when they are there, and MATH_LANG_BLESS=1 writes them again. -->\n<entity-facade-xml>\n",
            );
            for (e, a) in &original {
                out.push_str(&format!("    <{e}"));
                for (k, v) in a {
                    out.push_str(&format!(" {k}=\"{}\"", escape(v)));
                }
                out.push_str("/>\n");
            }
            out.push_str("</entity-facade-xml>\n");
            std::fs::write(dir.join("meta/FrameworkVocabulary.xml"), out).unwrap();
            return;
        }
        let copy = sorted(xml_rows_of(FRAMEWORK_VOCABULARY, "copy").unwrap().into_iter().filter(keep).collect());
        assert_eq!(copy.len(), original.len(), "meta/FrameworkVocabulary.xml: MATH_LANG_BLESS=1 writes it again");
        assert_eq!(copy, original, "meta/FrameworkVocabulary.xml differs from the framework's files: MATH_LANG_BLESS=1 writes it again");
    }
}
