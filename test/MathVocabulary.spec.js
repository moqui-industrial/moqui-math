/*
 * The vocabulary of the server comes from the database (Language.md 8.0): a unit, an enumeration or a ParameterDef
 * written while the server runs is known at the next translation, changed is read changed, deleted is no longer known;
 * with the seed loaded, the vocabulary of the database is that of the files; a run records the digest of its defaults.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.entity.find("moqui.math.ParameterDef").condition("parameterDefId", "VocArgminKind").deleteAll()
        ec.entity.find("moqui.basic.Enumeration").condition("enumTypeId", "VocKind").deleteAll()
        ec.entity.find("moqui.basic.EnumerationType").condition("enumTypeId", "VocKind").deleteAll()
        ec.entity.find("moqui.basic.Uom").condition("uomId", "in", ["LEN_vocfur", "LEN_vocfur2"]).deleteAll()
        for (const id of ["VOC_RUN_ONLY", "VOC_EDIT_ONLY"]) {
            ec.entity.find("moqui.security.UserGroupMember").condition("userId", id).deleteAll()
            ec.entity.find("moqui.security.UserGroupPermission").condition("userGroupId", id).deleteAll()
            ec.entity.find("moqui.security.UserGroup").condition("userGroupId", id).deleteAll()
            ec.entity.find("moqui.security.UserAccount").condition("userId", id).deleteAll()
        }
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const codes = (text) => call(S + "check#Math", { text }).diagnostics.map((d) => d.code + " " + d.message)

const UNIT = `definition VocUnit : CFD, Analysis
  let L ∈ ℝ₊ V/mol
  y ≔ 2 L
`

feature("a unit written while the server runs is known at the next translation, changed is read changed, deleted is unknown", {
    when() {
        login("john.doe")
        const before = codes(UNIT)
        ec.entity.makeValue("moqui.basic.Uom").setAll({ uomId: "LEN_vocfur", abbreviation: "V/mol",
            description: "Test unit", uomTypeEnumId: "UT_LENGTH_MEASURE" }).create()
        const known = codes(UNIT)
        const xml = call(S + "translate#Math", { text: UNIT }).xmlText
        ec.entity.find("moqui.basic.Uom").condition("uomId", "LEN_vocfur").one().set("abbreviation", "Pa/mol").update()
        const renamed = codes(UNIT)
        const renamedNew = codes(UNIT.replace("V/mol", "Pa/mol"))
        ec.entity.find("moqui.basic.Uom").condition("uomId", "LEN_vocfur").deleteAll()
        const deleted = codes(UNIT.replace("V/mol", "Pa/mol"))
        return { before, known, xml, renamed, renamedNew, deleted }
    },
    then({ before, known, xml, renamed, renamedNew, deleted }) {
        before.some((d) => d.startsWith("M008"))
        known.length == 0
        xml.includes('parameterUomId="LEN_vocfur"')
        renamed.some((d) => d.startsWith("M008"))
        renamedNew.length == 0
        deleted.some((d) => d.startsWith("M008"))
    }
})

const BRACKETED = `definition VocBracket : CFD, Analysis
  let L ∈ ℝ₊ [vfur]
  y ≔ 2 [vfur] + L
`

feature("a unit of a new name, written while the server runs, is written in square brackets", {
    when() {
        login("john.doe")
        const before = codes(BRACKETED)
        ec.entity.makeValue("moqui.basic.Uom").setAll({ uomId: "LEN_vocfur2", abbreviation: "vfur",
            description: "Test unit of a new name", uomTypeEnumId: "UT_LENGTH_MEASURE" }).create()
        const xml = call(S + "translate#Math", { text: BRACKETED }).xmlText
        ec.entity.find("moqui.basic.Uom").condition("uomId", "LEN_vocfur2").deleteAll()
        const after = codes(BRACKETED)
        return { before, xml, after }
    },
    then({ before, xml, after }) {
        before.some((d) => d.startsWith("M008") && d.includes("vfur"))
        xml.includes('parameterUomId="LEN_vocfur2"')
        after.some((d) => d.startsWith("M008"))
    }
})

const SETTING = `definition VocFit : Nlp, Optimisation
  min_{x ∈ ℝ}  (x − 1)²

model voc_fit ≔ VocFit solved by QuasiNewton with VocArgminKind = Beta
`

feature("an engine setting with choices of a new enumeration type, written while the server runs, is known with its choices", {
    when() {
        login("john.doe")
        const before = codes(SETTING)
        ec.entity.makeValue("moqui.basic.EnumerationType").setAll({ enumTypeId: "VocKind", description: "Test kinds" }).create()
        for (const [id, code, seq] of [["VocKindA", "Alpha", 1], ["VocKindB", "Beta", 2]])
            ec.entity.makeValue("moqui.basic.Enumeration").setAll({ enumId: id, enumTypeId: "VocKind", enumCode: code,
                sequenceNum: seq, description: code }).create()
        ec.entity.makeValue("moqui.math.ParameterDef").setAll({ parameterDefId: "VocArgminKind",
            parameterTypeEnumId: "PtEnumeration", classEnumId: "PcEngineArgmin", purposeEnumId: "PpSolverControl",
            parameterCode: "vocKind", parameterName: "Test kind", defaultEnumId: "VocKindA" }).create()
        const known = codes(SETTING)
        const wrong = codes(SETTING.replace("= Beta", "= Gamma"))
        ec.entity.find("moqui.basic.Enumeration").condition("enumId", "VocKindB").deleteAll()
        const gone = codes(SETTING)
        return { before, known, wrong, gone }
    },
    then({ before, known, wrong, gone }) {
        before.length > 0
        known.length == 0
        // the choices in the order of their sequenceNum, after the rows of the seed
        wrong.some((d) => d.includes("takes one of Alpha, Beta: given Gamma"))
        gone.some((d) => d.includes("takes one of Alpha: given Beta"))
    }
})

feature("with the seed loaded, the vocabulary of the database is that of the seed files", {
    when() {
        login("john.doe")
        return call(S + "compare#MathVocabulary", {})
    },
    then(out) {
        out.differences.length == 0
        out.same == true
    }
})

feature("a run records the digest of the defaults it was given, which changes with a default and comes back with it", {
    when() {
        login("john.doe")
        const text = SETTING.replace(" with VocArgminKind = Beta", "")
        const run = () => {
            const r = call(S + "run#MathModel", { text, outputs: ["x"], persist: true, replace: true })
            const rec = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId)
                .useCache(false).one()
            return { x: r.results.x, hash: JSON.parse(rec.parameters).defaultsHash }
        }
        const def = () => ec.entity.find("moqui.math.ParameterDef").condition("parameterDefId", "ArgminMaxIters").one()
        const was = def().defaultValue
        const first = run()
        def().set("defaultValue", was + 1).update()
        const changed = run()
        def().set("defaultValue", was).update()
        const back = run()
        return { first, changed, back }
    },
    then({ first, changed, back }) {
        /^sha256:/.test(first.hash)
        changed.hash != first.hash
        back.hash == first.hash
        Math.abs(Number(first.x) - 1) < 1e-6
    }
})

// two users of the test, each with one of the two permissions of models
const ONE = [["VOC_RUN_ONLY", "voc.runonly", "MATH_MODEL_RUN"], ["VOC_EDIT_ONLY", "voc.editonly", "MATH_MODEL_EDIT"]]
const TEXT = `definition VocTwice : Nlp, Optimisation
  min_{x ∈ ℝ}  (x − 2)²

model voc_twice ≔ VocTwice solved by QuasiNewton
`

feature("each service asks for its permission: a user with one of the two is refused where the other is needed", {
    allowMessageErrors: true,
    when() {
        // the password of john.doe, "moqui", as the demo users have it
        const demo = ec.entity.find("moqui.security.UserAccount").condition("username", "john.doe").useCache(false).one()
        for (const [userId, username, perm] of ONE) {
            ec.entity.makeValue("moqui.security.UserAccount").setAll({ userId, username, userFullName: username,
                currentPassword: demo.currentPassword, passwordSalt: demo.passwordSalt,
                passwordHashType: demo.passwordHashType }).createOrUpdate()
            ec.entity.makeValue("moqui.security.UserGroup").setAll({ userGroupId: userId, description: username }).createOrUpdate()
            ec.entity.makeValue("moqui.security.UserGroupPermission").setAll({ userGroupPermissionId: userId,
                userGroupId: userId, userPermissionId: perm, fromDate: ec.user.nowTimestamp }).createOrUpdate()
            ec.entity.makeValue("moqui.security.UserGroupMember").setAll({ userGroupId: userId, userId,
                fromDate: ec.user.nowTimestamp }).createOrUpdate()
        }
        const refused = (fn) => {
            try { fn() } catch (e) { ec.message.clearErrors(); return String(e) }
            const errors = ec.message.hasError() ? ec.message.getErrorsString() : ""
            ec.message.clearErrors()
            return errors
        }
        const tries = () => ({
            check: refused(() => call(S + "check#Math", { text: TEXT })),
            translate: refused(() => call(S + "translate#Math", { text: TEXT })),
            run: refused(() => call(S + "run#MathModel", { text: TEXT, outputs: ["x"] })),
            load: refused(() => call(S + "load#Math", { text: TEXT, persist: true, replace: true })),
            compare: refused(() => call(S + "compare#MathVocabulary", {})),
        })
        login("voc.runonly")
        const run = tries()
        login("voc.editonly")
        const edit = tries()
        login("john.doe")
        return { run, edit }
    },
    then({ run, edit }) {
        run.check == ""
        run.run == ""
        run.compare == ""
        run.translate.includes("MATH_MODEL_EDIT")
        run.load.includes("MATH_MODEL_EDIT")
        edit.translate == ""
        edit.check.includes("MATH_MODEL_RUN")
        edit.run.includes("MATH_MODEL_RUN")
        edit.load.includes("MATH_MODEL_RUN")
        edit.compare.includes("MATH_MODEL_RUN")
    }
})

feature("on the server a currency is a unit, the six bare units of the seed are units, and a name without a Uom is M008 with its reason, as the files alone say (R011, R013)", {
    when() {
        login("john.doe")
        const check = (unit) => (call(S + "check#Math", { text: "definition U : LinearAlgebra\n  let x ∈ ℝ " + unit + "\n" }).diagnostics || [])
        const bare = ["rad", "deg", "N", "Hz", "W", "V"].map(check)
        return { usd: check("USD"), bare, missing: check("[zq]"), w: check("[w]"), kelvin: check("K"),
            mixed: call(S + "check#Math", { text: "definition T : LinearAlgebra\n  let a ∈ ℝ [C],  b ∈ ℝ [K]\n  d ≔ a + b\n" }).diagnostics || [] }
    },
    then({ usd, bare, missing, w, kelvin, mixed }) {
        usd.length == 0 && w.length == 0 && kelvin.length == 0
        bare.every(d => d.length == 0)
        missing.length == 1 && missing[0].code == "M008" && missing[0].message.includes("`zq`")
        mixed.length == 1 && mixed[0].code == "M008" && mixed[0].message.includes("`C` vs `K`")
    }
})
