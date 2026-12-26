/*
 * The scope of browsing the catalog (CompositionPlan A2, MC15): a user who holds MATH_CATALOG_VIEW alone browses the
 * catalog and the implementations of a pattern, and is refused every service that runs, checks, reads or writes a
 * model. Each permission is its own (Language.md 11.4).
 */
const READER = "CatScope_Reader"
const GROUP = "CatScope_Readers"

function ensureReader() {
    ec.artifactExecution.disableAuthz()
    try {
        ec.entity.makeValue("moqui.security.UserGroup").setAll({ userGroupId: GROUP, description: "Catalog scope readers" }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroupPermission").setAll({ userGroupPermissionId: "CatScope_UGP",
            userGroupId: GROUP, userPermissionId: "MATH_CATALOG_VIEW", fromDate: 0 }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserAccount").setAll({ userId: "CatScope_U", username: READER,
            userFullName: READER, disabled: "N" }).createOrUpdate()
        ec.entity.makeValue("moqui.security.UserGroupMember").setAll({ userGroupId: GROUP, userId: "CatScope_U",
            fromDate: 0 }).createOrUpdate()
    } finally {
        ec.artifactExecution.enableAuthz()
    }
}

spec({
    setupSpec() {
        ensureReader()
        ec.user.internalLoginUser(READER)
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
const TEXT = "definition CatScopeSum : LinearAlgebra\n  let a, b ∈ ℝ\n  s ≔ a + b\n\nmodel catscope ≔ CatScopeSum solved by Direct\n"

const refusal = (fn) => {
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

feature("browsing the catalog alone grants neither running, checking, reading nor writing a model", {
    when() {
        const roots = call(S + "get#MathCatalogRoots", {}).roots
        const patterns = call(S + "get#MathPatternImplementations", { mathModelDefId: "PatternResidualBlock" })
        return {
            roots,
            patternId: patterns.patternId,
            run: refusal(() => call(S + "run#MathModel", { text: TEXT, inputs: { a: 1, b: 2 }, outputs: ["s"] })),
            check: refusal(() => call(S + "check#Math", { text: TEXT })),
            load: refusal(() => call(S + "load#Math", { text: TEXT, persist: true })),
            read: refusal(() => call(S + "read#MathModel", { mathModelId: "catscope" })),
            written: ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "CatScopeSum").useCache(false).one(),
        }
    },
    then({ roots, patternId, run, check, load, read, written }) {
        roots != null
        patternId == "PatternResidualBlock"
        String(run).includes("MATH_MODEL_RUN")
        String(check).includes("MATH_MODEL_RUN")
        String(load).includes("MATH_MODEL")
        String(read).includes("MATH_MODEL_RUN")
        written == null
    }
})
