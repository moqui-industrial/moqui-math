/*
 * Navigable catalog of MathModelDef records: categories, temporal DAG rollups,
 * memberships, multi-axis search, pattern separation, limits, and validation.
 * Covers the C01-C26 verification matrix (docs/Catalog.md).
 */
const CURATOR_USER = "CatT_Curator"
const READER_USER = "CatT_Reader"
const NONE_USER = "CatT_NoAccess"
const CURATOR_GROUP = "CatT_Curators"
const READER_GROUP = "CatT_Readers"

function ensureCatalogUsers() {
    ec.artifactExecution.disableAuthz()
    try {
        ec.entity.makeValue("moqui.security.UserGroup").setAll({ userGroupId: CURATOR_GROUP, description: "Catalog Test Curators" }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroup").setAll({ userGroupId: READER_GROUP, description: "Catalog Test Readers" }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroupPermission").setAll({
            userGroupPermissionId: "CatT_UGP_CV", userGroupId: CURATOR_GROUP, userPermissionId: "MATH_CATALOG_VIEW", fromDate: 0
        }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroupPermission").setAll({
            userGroupPermissionId: "CatT_UGP_CE", userGroupId: CURATOR_GROUP, userPermissionId: "MATH_CATALOG_EDIT", fromDate: 0
        }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroupPermission").setAll({
            userGroupPermissionId: "CatT_UGP_RV", userGroupId: READER_GROUP, userPermissionId: "MATH_CATALOG_VIEW", fromDate: 0
        }).createOrUpdate()
        for (const [uid, username] of [["CatT_U_CUR", CURATOR_USER], ["CatT_U_RDR", READER_USER], ["CatT_U_NON", NONE_USER]]) {
            ec.entity.makeValue("moqui.security.UserAccount").setAll({
                userId: uid, username: username, userFullName: username, disabled: "N"
            }).createOrUpdate()
        }
        ec.entity.makeValue("moqui.security.UserGroupMember").setAll({
            userGroupId: CURATOR_GROUP, userId: "CatT_U_CUR", fromDate: 0
        }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroupMember").setAll({
            userGroupId: READER_GROUP, userId: "CatT_U_RDR", fromDate: 0
        }).createOrUpdate()
    } finally {
        ec.artifactExecution.enableAuthz()
    }
}

spec({
    setupSpec() {
        ensureCatalogUsers()
        ec.user.internalLoginUser(CURATOR_USER)
    },
    cleanupSpec() {
        ec.user.logoutLocal()
    },
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const P = "CatT_"

const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    const errors = ec.message.hasError() ? ec.message.getErrorsString() : null
    ec.message.clearErrors()
    return errors
}

const ts = (iso) => ec.l10n.parseTimestamp(iso, "yyyy-MM-dd HH:mm:ss")
const inDays = (n) => ec.l10n.addPeriod(ec.user.nowTimestamp, n, "TF_day")

const cleanupPrefix = () => {
    const cats = ec.entity.find("moqui.math.MathModelDefCategory")
        .condition("mathModelDefCategoryId", "like", P + "%").useCache(false).list()
        .map(c => c.mathModelDefCategoryId)
    if (cats.length > 0) {
        ec.entity.find("moqui.math.MathModelDefCategoryMember")
            .condition("mathModelDefCategoryId", "in", cats).deleteAll()
        ec.entity.find("moqui.math.MathModelDefCategoryRollup")
            .condition("parentCategoryId", "in", cats).deleteAll()
        ec.entity.find("moqui.math.MathModelDefCategoryRollup")
            .condition("mathModelDefCategoryId", "in", cats).deleteAll()
        ec.entity.find("moqui.math.MathModelDefCategory")
            .condition("mathModelDefCategoryId", "in", cats).deleteAll()
    }
    const defs = ec.entity.find("moqui.math.MathModelDef")
        .condition("mathModelDefId", "like", P + "%").useCache(false).list()
        .map(d => d.mathModelDefId)
    if (defs.length > 0) {
        ec.entity.find("moqui.math.MathModelDefComposition")
            .condition("mathModelDefId", "in", defs).deleteAll()
        ec.entity.find("moqui.math.MathModelDefComposition")
            .condition("toMathModelDefId", "in", defs).deleteAll()
        ec.entity.find("moqui.math.MathModelDef")
            .condition("mathModelDefId", "in", defs).deleteAll()
    }
    ec.entity.find("moqui.basic.Enumeration")
        .condition("enumId", "like", P + "%").deleteAll()
}

const mkCat = (id, axis, name) =>
    call(S + "store#MathModelDefCategory", {
        mathModelDefCategoryId: P + id,
        categoryTypeEnumId: axis || "MdctyDiscipline",
        categoryName: name || id
    }).mathModelDefCategoryId

const mkRollup = (parent, child, fromDate, thruDate, seq) =>
    call(S + "store#MathModelDefCategoryRollup", {
        parentCategoryId: P + parent,
        mathModelDefCategoryId: P + child,
        fromDate: fromDate || null,
        thruDate: thruDate || null,
        sequenceNum: seq != null ? seq : null
    }).mathModelDefCategoryRollupId

const mkDef = (id, typeId, name) => {
    ec.entity.makeValue("moqui.math.MathModelDef").setAll({
        mathModelDefId: P + id,
        modelName: name || id,
        modelTypeEnumId: typeId || "MmtDlModel"
    }).createOrUpdate()
    return P + id
}

const mkMember = (catId, defId, fromDate, thruDate) =>
    call(S + "store#MathModelDefCategoryMember", {
        mathModelDefCategoryId: P + catId,
        mathModelDefId: P + defId,
        fromDate: fromDate || null,
        thruDate: thruDate || null
    }).mathModelDefCategoryMemberId

feature("C01/C13: seeded catalog has 6 axes, 52 categories, 47 rollups, 27 memberships, and 9 design patterns", {
    when() {
        cleanupPrefix()
        const axes = Number(ec.entity.find("moqui.basic.Enumeration")
            .condition("enumTypeId", "MathModelDefCategoryType").useCache(false).count())
        const cats = Number(ec.entity.find("moqui.math.MathModelDefCategory").useCache(false).count())
        const rollups = Number(ec.entity.find("moqui.math.MathModelDefCategoryRollup").useCache(false).count())
        const members = Number(ec.entity.find("moqui.math.MathModelDefCategoryMember").useCache(false).count())
        const fromRoot = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: "MdcPatterns", includeDescendants: true, pageSize: 50
        })
        const directRoot = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: "MdcPatterns", includeDescendants: false, pageSize: 50
        })
        const valid = call(S + "validate#MathCatalog", {})
        return { axes, cats, rollups, members, fromRoot, directRoot, valid }
    },
    then({ axes, cats, rollups, members, fromRoot, directRoot, valid }) {
        axes >= 6
        cats >= 52
        rollups >= 47
        members >= 27
        fromRoot.totalCount == 9
        directRoot.totalCount == 0
        valid.valid == true
    }
})

feature("C03/C04: invalid categories, self-loops, cycles, and cross-axis edges are rejected", {
    when() {
        cleanupPrefix()
        mkCat("A", "MdctyDiscipline", "A")
        mkCat("B", "MdctyDiscipline", "B")
        mkCat("C", "MdctyDiscipline", "C")
        mkCat("T", "MdctyTask", "T")
        mkRollup("A", "B")
        mkRollup("B", "C")
        const errEmpty = failure(() => call(S + "store#MathModelDefCategory", {
            mathModelDefCategoryId: P + "Empty", categoryTypeEnumId: "MdctyDiscipline", categoryName: "   "
        }))
        const errBadAxis = failure(() => call(S + "store#MathModelDefCategory", {
            mathModelDefCategoryId: P + "BadAxis", categoryTypeEnumId: "NotAnAxis", categoryName: "Bad"
        }))
        const errSelf = failure(() => mkRollup("A", "A"))
        const errCycle = failure(() => mkRollup("C", "A"))
        const errCross = failure(() => mkRollup("A", "T"))
        const errMissingDef = failure(() => call(S + "store#MathModelDefCategoryMember", {
            mathModelDefCategoryId: P + "A", mathModelDefId: P + "DoesNotExist"
        }))
        cleanupPrefix()
        return { errEmpty, errBadAxis, errSelf, errCycle, errCross, errMissingDef }
    },
    then({ errEmpty, errBadAxis, errSelf, errCycle, errCross, errMissingDef }) {
        errEmpty && errEmpty.includes("E040")
        errBadAxis && errBadAxis.includes("E041")
        errSelf && errSelf.includes("E041")
        errCycle && errCycle.includes("E042")
        errCross && errCross.includes("E041")
        errMissingDef && errMissingDef.includes("E041")
    }
})

feature("C05/C06/C07: temporal half-open intervals, future cycles, and non-overlapping cycles", {
    when() {
        cleanupPrefix()
        mkCat("A"); mkCat("B"); mkCat("C")
        // C05: adjacent reversal [1,5) and [5,9) allowed
        mkRollup("A", "B", inDays(1), inDays(5))
        mkRollup("B", "A", inDays(5), inDays(9))
        const at5 = call(S + "get#MathCategoryChildren", { parentCategoryId: P + "A", asOf: inDays(5) })
        const at5B = call(S + "get#MathCategoryChildren", { parentCategoryId: P + "B", asOf: inDays(5) })

        // C06: future overlapping cycle [1,10), [4,8), [6,12) rejected on [6,8)
        cleanupPrefix()
        mkCat("A"); mkCat("B"); mkCat("C")
        mkRollup("A", "B", inDays(1), inDays(10))
        mkRollup("B", "C", inDays(4), inDays(8))
        const futureCycleErr = failure(() => mkRollup("C", "A", inDays(6), inDays(12)))

        // C07: non-overlapping cycle [1,4), [3,6), [5,8) allowed
        cleanupPrefix()
        mkCat("A"); mkCat("B"); mkCat("C")
        mkRollup("A", "B", inDays(1), inDays(4))
        mkRollup("B", "C", inDays(3), inDays(6))
        const nonOverlapId = mkRollup("C", "A", inDays(5), inDays(8))
        cleanupPrefix()
        return { at5, at5B, futureCycleErr, nonOverlapId }
    },
    then({ at5, at5B, futureCycleErr, nonOverlapId }) {
        at5.children.length == 0
        at5B.children.length == 1
        futureCycleErr && futureCycleErr.includes("E042")
        nonOverlapId != null
    }
})

feature("C08/C09/C10: diamond future cycle, overlap rejection, adjacency, and close idempotency", {
    when() {
        cleanupPrefix()
        mkCat("F"); mkCat("P"); mkCat("M1"); mkCat("M2")
        mkRollup("F", "M1", inDays(-10), inDays(-1))
        mkRollup("M1", "P", inDays(-10), inDays(-1))
        mkRollup("F", "M2", inDays(5), inDays(15))
        mkRollup("M2", "P", inDays(5), inDays(15))
        const diamondCycleErr = failure(() => mkRollup("P", "F", inDays(8), inDays(12)))

        // C09/C10: member overlap vs adjacent reopen & double-close
        mkDef("D1")
        const m1 = mkMember("F", "D1", inDays(0), inDays(5))
        const ovErr = failure(() => mkMember("F", "D1", inDays(3), inDays(7)))
        const m2 = mkMember("F", "D1", inDays(5), null)
        const closeAgainErr = failure(() => call(S + "close#MathModelDefCategoryMember", {
            mathModelDefCategoryMemberId: m1, thruDate: inDays(6)
        }))
        cleanupPrefix()
        return { diamondCycleErr, ovErr, m2, closeAgainErr }
    },
    then({ diamondCycleErr, ovErr, m2, closeAgainErr }) {
        diamondCycleErr && diamondCycleErr.includes("E042")
        ovErr && ovErr.includes("E041")
        m2 != null
        closeAgainErr && closeAgainErr.includes("E041")
    }
})

feature("C11: DB-injected cycle is detected by validate#MathCatalog and traversal", {
    when() {
        cleanupPrefix()
        mkCat("A"); mkCat("B")
        mkRollup("A", "B", inDays(-1), null)
        ec.entity.makeValue("moqui.math.MathModelDefCategoryRollup").setAll({
            mathModelDefCategoryRollupId: P + "BAD_EDGE",
            parentCategoryId: P + "B",
            mathModelDefCategoryId: P + "A",
            fromDate: inDays(-1)
        }).create()
        const valid = call(S + "validate#MathCatalog", {})
        const searchErr = failure(() => call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: P + "A", includeDescendants: true
        }))
        cleanupPrefix()
        return { valid, searchErr }
    },
    then({ valid, searchErr }) {
        valid.valid == false && valid.errors.some(e => e.code == "E042")
        searchErr && searchErr.includes("E042")
    }
})

feature("C12/C14: MdcEstimation diamond produces two paths and deduplicated pagination", {
    when() {
        const catInfo = call(S + "get#MathModelDefCategories", {
            mathModelDefId: "PatternStateEstimator", includeAncestors: true
        })
        const p1 = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: "MdcDisciplines", includeDescendants: true, pageIndex: 0, pageSize: 1
        })
        const p2 = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: "MdcDisciplines", includeDescendants: true, pageIndex: 0, pageSize: 2
        })
        const p5 = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: "MdcDisciplines", includeDescendants: true, pageIndex: 0, pageSize: 5
        })
        const estCount = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: "MdcDisciplines", includeDescendants: true,
            searchText: "StateEstimator", pageSize: 50
        })
        return { catInfo, p1, p2, p5, estCount }
    },
    then({ catInfo, p1, p2, p5, estCount }) {
        catInfo.paths.filter(p => p.nodeIds.includes("MdcEstimation")).length >= 2
        p1.totalCount == p2.totalCount && p2.totalCount == p5.totalCount
        estCount.totalCount == 1
    }
})

feature("C15/C17/C21: pattern separation, revision isolation, and custom Unicode axis", {
    when() {
        cleanupPrefix()
        mkDef("Root", "MmtDlModel", "Root Model")
        mkDef("Block", "MmtDlModel", "Residual Block Impl")
        call(S + "store#MathModelDefComposition", {
            mathModelDefId: P + "Root", toMathModelDefId: P + "Block",
            compositionTypeEnumId: "MdctComponent", occurrenceName: "blk1", sequenceNum: 1
        })
        call(S + "store#MathModelDefComposition", {
            mathModelDefId: P + "Block", toMathModelDefId: "PatternResidualBlock",
            compositionTypeEnumId: "MdctImplements"
        })
        const impls = call(S + "get#MathPatternImplementations", { mathModelDefId: "PatternResidualBlock" })
        const usedBy = call(S + "get#MathModelDefComposition", { toMathModelDefId: P + "Block" }).usedBy

        // C21: custom axis + Unicode homonyms
        ec.entity.makeValue("moqui.basic.Enumeration").setAll({
            enumId: P + "AxisCustom", enumTypeId: "MathModelDefCategoryType", description: "Custom Axis"
        }).create()
        mkCat("Uni1", P + "AxisCustom", "Ottimizzazione ω")
        mkCat("Uni2", P + "AxisCustom", "Ottimizzazione ω")
        const uniRoots = call(S + "get#MathCatalogRoots", { categoryTypeEnumId: P + "AxisCustom" })

        cleanupPrefix()
        return { impls, usedBy, uniRoots }
    },
    then({ impls, usedBy, uniRoots }) {
        impls.implementations.some(i => i.mathModelDefId == P + "Block")
        !impls.implementations.some(i => i.mathModelDefId == P + "Root")
        usedBy.some(u => u.mathModelDefId == P + "Root")
        uniRoots.roots.length == 2
    }
})

feature("C20: server-side permissions separate curator, reader, and no-access users", {
    when() {
        ec.user.internalLoginUser(READER_USER)
        const readerRoots = call(S + "get#MathCatalogRoots", { categoryTypeEnumId: "MdctyDiscipline" })
        const readerWriteErr = failure(() => call(S + "store#MathModelDefCategory", {
            mathModelDefCategoryId: P + "Forbidden", categoryTypeEnumId: "MdctyDiscipline", categoryName: "Nope"
        }))
        ec.user.internalLoginUser(NONE_USER)
        const noneReadErr = failure(() => call(S + "get#MathCatalogRoots", { categoryTypeEnumId: "MdctyDiscipline" }))
        const noneWriteErr = failure(() => call(S + "store#MathModelDefCategory", {
            mathModelDefCategoryId: P + "Forbidden", categoryTypeEnumId: "MdctyDiscipline", categoryName: "Nope"
        }))
        ec.user.internalLoginUser(CURATOR_USER)
        return { readerRoots, readerWriteErr, noneReadErr, noneWriteErr }
    },
    then({ readerRoots, readerWriteErr, noneReadErr, noneWriteErr }) {
        readerRoots.roots.length > 0
        readerWriteErr && readerWriteErr.includes("E040")
        noneReadErr && noneReadErr.includes("E040")
        noneWriteErr && noneWriteErr.includes("E040")
    }
})

feature("C13 exact breakdown: 5 structural, 2 behavioral, 1 creational, 1 numerical", {
    when() {
        const countOf = (id) => call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: id, includeDescendants: true, pageSize: 50
        }).totalCount
        return {
            structural: countOf("MdcStructural"),
            behavioral: countOf("MdcBehavioral"),
            creational: countOf("MdcCreational"),
            numerical: countOf("MdcNumericalPatterns"),
            rootDirect: call(S + "find#MathModelDefsByCategory", {
                mathModelDefCategoryId: "MdcPatterns", includeDescendants: false, pageSize: 50
            }).totalCount
        }
    },
    then({ structural, behavioral, creational, numerical, rootDirect }) {
        structural == 5
        behavioral == 2
        creational == 1
        numerical == 1
        rootDirect == 0
    }
})

feature("C14 multi-page DB pagination and exact multi-axis set assertions", {
    when() {
        const collectAll = (pageSize) => {
            const ids = []
            let pageIndex = 0
            let total = null
            while (true) {
                const res = call(S + "find#MathModelDefsByCategory", {
                    mathModelDefCategoryId: "MdcPatterns", includeDescendants: true, pageIndex, pageSize
                })
                if (total == null) total = res.totalCount
                for (const r of res.results) ids.push(r.mathModelDefId)
                if (res.results.length === 0 || ids.length >= total) break
                pageIndex++
            }
            return { ids, total, uniqueCount: new Set(ids).size }
        }
        const idsOf = (categoryIds) => call(S + "find#MathModelDefsByCategory", {
            categoryIds, includeDescendants: true, pageSize: 50
        }).results.map(r => r.mathModelDefId).sort()
        const p1 = collectAll(1)
        const p2 = collectAll(2)
        const p5 = collectAll(5)
        return {
            p1, p2, p5,
            structural: idsOf(["MdcStructural"]),
            behavioral: idsOf(["MdcBehavioral"]),
            structOrBehav: idsOf(["MdcStructural", "MdcBehavioral"]),
            behavAndEst: idsOf(["MdcBehavioral", "MdcEstimate"]),
            structAndEst: idsOf(["MdcStructural", "MdcEstimate"]),
            discAndBehav: idsOf(["MdcDisciplines", "MdcBehavioral"]),
            creatAndIdent: idsOf(["MdcCreational", "MdcIdentify"])
        }
    },
    then({ p1, p2, p5, structural, behavioral, structOrBehav, behavAndEst, structAndEst, discAndBehav, creatAndIdent }) {
        const expStruct = "PatternEncoderDecoder,PatternEnsemble,PatternGreyBox,PatternPipeline,PatternResidualBlock"
        const expBehav = "PatternModelPredictiveControl,PatternStateEstimator"
        const expUnion = "PatternEncoderDecoder,PatternEnsemble,PatternGreyBox,PatternModelPredictiveControl,PatternPipeline,PatternResidualBlock,PatternStateEstimator"
        p1.total == 9 && p1.uniqueCount == 9 && p1.ids.length == 9
        p2.total == 9 && p2.uniqueCount == 9 && p2.ids.join(",") == p1.ids.join(",")
        p5.total == 9 && p5.uniqueCount == 9 && p5.ids.join(",") == p1.ids.join(",")
        structural.join(",") == expStruct
        behavioral.join(",") == expBehav
        structOrBehav.join(",") == expUnion
        behavAndEst.join(",") == "PatternStateEstimator"
        structAndEst.length == 0
        discAndBehav.join(",") == expBehav
        creatAndIdent.join(",") == "PatternIdentification"
    }
})

feature("P0/P1 millisecond precision asOf and get#MathPatternImplementations def validity", {
    when() {
        cleanupPrefix()
        mkCat("MsCat", "MdctyDiscipline", "MsCat")
        ec.entity.makeValue("moqui.math.MathModelDef").setAll({
            mathModelDefId: P + "MsDef", modelName: "MsDef",
            modelTypeEnumId: "MmtDlModel",
            fromDate: "2026-12-24T10:15:30.500Z"
        }).create()
        mkMember("MsCat", "MsDef", "2026-12-24T00:00:00.000Z", null)
        call(S + "store#MathModelDefComposition", {
            mathModelDefId: P + "MsDef", toMathModelDefId: "PatternResidualBlock",
            compositionTypeEnumId: "MdctImplements", fromDate: "2026-12-24T00:00:00.000Z"
        })
        const before = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: P + "MsCat", asOf: "2026-12-24T10:15:30.499Z"
        })
        const exact = call(S + "find#MathModelDefsByCategory", {
            mathModelDefCategoryId: P + "MsCat", asOf: "2026-12-24T10:15:30.500Z"
        })
        const implBefore = call(S + "get#MathPatternImplementations", {
            mathModelDefId: "PatternResidualBlock", asOf: "2026-12-24T10:15:30.499Z"
        })
        const implExact = call(S + "get#MathPatternImplementations", {
            mathModelDefId: "PatternResidualBlock", asOf: "2026-12-24T10:15:30.500Z"
        })
        cleanupPrefix()
        return { before, exact, implBefore, implExact }
    },
    then({ before, exact, implBefore, implExact }) {
        !before.results.some(r => r.mathModelDefId == P + "MsDef")
        exact.results.some(r => r.mathModelDefId == P + "MsDef")
        !implBefore.implementations.some(i => i.mathModelDefId == P + "MsDef")
        implExact.implementations.some(i => i.mathModelDefId == P + "MsDef")
    }
})

feature("P1 shared timestamp helper treats UTC Z and +/-HH:MM offsets identically", {
    when() {
        const { millis } = ec.resource.script("component://moqui-math/service/moqui/math/CatalogTime.js")
        return {
            utc: millis("2026-12-24T10:15:30.500Z"),
            rome: millis("2026-12-24T11:15:30.500+01:00"),
            ny: millis("2026-12-24T05:15:30.500-05:00")
        }
    },
    then({ utc, rome, ny }) {
        Number.isFinite(utc) && utc == rome && utc == ny
    }
})

feature("P0 DAG longest-path depth rejects shortcut A->B->C->D + A->C when maxDepth=2", {
    when() {
        cleanupPrefix()
        mkCat("A"); mkCat("B"); mkCat("C"); mkCat("D")
        mkRollup("A", "B")
        mkRollup("B", "C")
        mkRollup("C", "D")
        mkRollup("A", "C")
        const { millis } = ec.resource.script("component://moqui-math/service/moqui/math/CatalogTime.js")
        const src = ec.resource.script("component://moqui-math/service/moqui/math/Catalog.js")
        const err = failure(() => src.expandDescendants([P + "A"], millis(ec.user.nowTimestamp), {
            pageSize: 50, maxPageSize: 200, maxNodes: 100, maxPaths: 100, maxDepth: 2
        }))
        const ok = src.expandDescendants([P + "A"], millis(ec.user.nowTimestamp), {
            pageSize: 50, maxPageSize: 200, maxNodes: 100, maxPaths: 100, maxDepth: 3
        })
        cleanupPrefix()
        return { err, ok }
    },
    then({ err, ok }) {
        err && err.includes("E043")
        ok.length == 4
    }
})

feature("C17 MdctReplacement isolation: classifying or closing revision A leaves revision B intact", {
    when() {
        cleanupPrefix()
        mkCat("RevCat", "MdctyDiscipline", "RevCat")
        mkDef("RevA", "MmtDlModel", "Revision A")
        mkDef("RevB", "MmtDlModel", "Revision B")
        call(S + "store#MathModelDefComposition", {
            mathModelDefId: P + "RevB", toMathModelDefId: P + "RevA",
            compositionTypeEnumId: "MdctReplacement"
        })
        const mA = mkMember("RevCat", "RevA", inDays(-5), null)
        const mB = mkMember("RevCat", "RevB", inDays(-5), null)
        call(S + "close#MathModelDefCategoryMember", {
            mathModelDefCategoryMemberId: mA, thruDate: inDays(0)
        })
        const catsA = call(S + "get#MathModelDefCategories", { mathModelDefId: P + "RevA" })
        const catsB = call(S + "get#MathModelDefCategories", { mathModelDefId: P + "RevB" })
        cleanupPrefix()
        return { catsA, catsB }
    },
    then({ catsA, catsB }) {
        catsA.categories.length == 0
        catsB.categories.length == 1 && catsB.categories[0].mathModelDefCategoryId == P + "RevCat"
    }
})

feature("P0 temporal coherence: asOf propagates to get#MathModelDefComposition and filters MathModelDef validity", {
    when() {
        cleanupPrefix()
        mkCat("TimeCat", "MdctyDiscipline", "TimeCat")
        mkDef("Parent", "MmtDlModel", "Parent")
        mkDef("OldChild", "MmtDlModel", "OldChild")
        mkDef("NewChild", "MmtDlModel", "NewChild")
        ec.entity.makeValue("moqui.math.MathModelDef").setAll({
            mathModelDefId: P + "FutureDef", modelName: "FutureDef",
            modelTypeEnumId: "MmtDlModel", fromDate: inDays(10)
        }).create()
        mkMember("TimeCat", "FutureDef", inDays(-1), null)
        mkMember("TimeCat", "Parent", inDays(-20), null)

        call(S + "store#MathModelDefComposition", {
            mathModelDefId: P + "Parent", toMathModelDefId: P + "OldChild",
            compositionTypeEnumId: "MdctComponent", occurrenceName: "part",
            fromDate: inDays(-15), thruDate: inDays(-2)
        })
        call(S + "store#MathModelDefComposition", {
            mathModelDefId: P + "Parent", toMathModelDefId: P + "NewChild",
            compositionTypeEnumId: "MdctComponent", occurrenceName: "part",
            fromDate: inDays(-2)
        })

        const billPast = call(S + "get#MathModelDefComposition", { mathModelDefId: P + "Parent", asOf: inDays(-5) })
        const billNow = call(S + "get#MathModelDefComposition", { mathModelDefId: P + "Parent", asOf: inDays(0) })
        const usedPast = call(S + "get#MathModelDefComposition", { toMathModelDefId: P + "OldChild", asOf: inDays(-5) })
        const searchNow = call(S + "find#MathModelDefsByCategory", { mathModelDefCategoryId: P + "TimeCat", asOf: inDays(0) })
        const searchFuture = call(S + "find#MathModelDefsByCategory", { mathModelDefCategoryId: P + "TimeCat", asOf: inDays(15) })
        cleanupPrefix()
        return { billPast, billNow, usedPast, searchNow, searchFuture }
    },
    then({ billPast, billNow, usedPast, searchNow, searchFuture }) {
        billPast.components.length == 1 && billPast.components[0].mathModelDefId == P + "OldChild"
        billNow.components.length == 1 && billNow.components[0].mathModelDefId == P + "NewChild"
        usedPast.usedBy.length == 1 && usedPast.usedBy[0].mathModelDefId == P + "Parent"
        !searchNow.results.some(r => r.mathModelDefId == P + "FutureDef")
        searchFuture.results.some(r => r.mathModelDefId == P + "FutureDef")
    }
})
