/*
 * Verification spec for M1 seed data (T1.1–T1.7).
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

feature("M1 differential operators and TapIndexSet exist", {
    expect() {
        ["TtTimeDerivative", "TtDivergence", "TtLaplacian", "TtCurl"].every(id =>
            ec.entity.find("moqui.basic.Enumeration").condition("enumId", id).one() != null
        )
        ec.entity.find("moqui.basic.Enumeration").condition("enumId", "TapIndexSet").one() != null
    }
})

feature("M1 role symbols support global defaults and per-transformation overrides", {
    when() {
        const w = ec.entity.find("moqui.basic.Enumeration").condition("enumId", "TotKernelTensor").one()
        const b = ec.entity.find("moqui.basic.Enumeration").condition("enumId", "TotBiasTensor").one()
        const lnGamma = ec.entity.find("moqui.basic.EnumGroupMember")
            .condition("enumGroupEnumId", "TtLayerNorm").condition("enumId", "TotKernelTensor").one()
        const lnBeta = ec.entity.find("moqui.basic.EnumGroupMember")
            .condition("enumGroupEnumId", "TtLayerNorm").condition("enumId", "TotBiasTensor").one()
        return { w, b, lnGamma, lnBeta }
    },
    then({ w, b, lnGamma, lnBeta }) {
        w.enumCode == "weight"
        w.optionValue == "W"
        b.enumCode == "bias"
        b.optionValue == "b"
        lnGamma.memberInfo == "γ"
        lnBeta.memberInfo == "β"
    }
})

feature("M1 solving methods, engines, MmCntMath, PpBoundaryCondition and security seed exist", {
    expect() {
        ["MmsmDirect", "MmsmFaer", "MmsmClarabel", "MmsmHighs", "MmsmScip", "MmCntMath"].every(id =>
            ec.entity.find("moqui.basic.Enumeration").condition("enumId", id).one() != null
        )
        const ppbc = ec.entity.find("moqui.basic.Enumeration").condition("enumId", "PpBoundaryCondition").list()
        ppbc.length == 1
        ppbc[0].parentEnumId == null
        ec.entity.find("moqui.security.UserPermission").condition("userPermissionId", "MATH_MODEL_RUN").one() != null
        ec.entity.find("moqui.security.UserPermission").condition("userPermissionId", "MATH_MODEL_EDIT").one() != null
        ec.entity.find("moqui.security.ArtifactGroup").condition("artifactGroupId", "MOQUI_MATH_SERVICES").one() != null
    }
})
