/*
 * MathModelDefIdentification follows the MR Moqui convention for dated associations (plans/archive/Data-Model-Review.md
 * K1, as ProductIdentification): a sequenced id per period, fromDate and thruDate ordinary fields, the period
 * [fromDate, thruDate). Checks ID01–ID13 of docs/release-checks.csv.
 */
const E = "moqui.math.MathModelDefIdentification"
const load = xml => ec.entity.makeDataLoader().xmlText(xml).load()
const ts = text => ec.l10n.parseTimestamp(text, "yyyy-MM-dd HH:mm:ss")
const rows = def => ec.entity.find(E).condition("mathModelDefId", def).orderBy("fromDate").useCache(false).list()
const failure = run => {
    try {
        run()
        return ec.message.hasError() ? String(ec.message.getErrorsString()) : null
    } catch (error) {
        return String(error && error.message ? error.message : error)
    } finally {
        ec.message.clearErrors()
    }
}
const DEF = `<entity-facade-xml type="seed">
    <moqui.math.MathModelDef mathModelDefId="IdentDef" modelName="Identification probe" modelTypeEnumId="MmtDlFeedforward"
        usageContextEnumId="MmucInference" domainEnumId="MmdEngineering" versionNumber="1" releaseStatusId="MathModelDraft"/>
    <moqui.math.MathModelDefIdentification mathModelDefIdentificationId="IdentDefHf" mathModelDefId="IdentDef"
        externalSystemEnumId="MmesHfHub" fromDate="2026-01-01 00:00:00" thruDate="2026-07-01 00:00:00"
        externalId="org/model" externalVersion="a1b2"/>
</entity-facade-xml>`

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        load(DEF)
    },
    cleanup() {
        ec.entity.find(E).condition("mathModelDefId", "IdentDef").deleteAll()
        ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "IdentDef").deleteAll()
        ec.artifactExecution.enableAuthz()
    }
})

feature("an identification has its own id per period, and the periods are read as of a date", {
    when() {
        // ID02 the seed loaded again: still one row, its id
        load(DEF)
        const after = rows("IdentDef")
        const add = (fields, sequenced = true) => {
            const v = ec.entity.makeValue(E).setAll(Object.assign({ mathModelDefId: "IdentDef", externalSystemEnumId: "MmesHfHub" }, fields))
            if (sequenced) v.setSequencedIdPrimary()
            v.create()
            return v
        }
        // ID03 correcting fromDate keeps the id; ID11 the change is audited with the model and the system
        const first = ec.entity.find(E).condition("mathModelDefIdentificationId", "IdentDefHf").useCache(false).one()
        first.fromDate = ts("2025-12-01 00:00:00"); first.update()
        const corrected = ec.entity.find(E).condition("mathModelDefIdentificationId", "IdentDefHf").useCache(false).one()
        const audit = ec.entity.find("moqui.entity.EntityAuditLog").condition("changedEntityName", E)
            .condition("pkPrimaryValue", "IdentDefHf").condition("changedFieldName", "fromDate").useCache(false).list()
        // ID04 a contiguous period, ID09 the same id at another revision
        add({ fromDate: ts("2026-07-01 00:00:00"), thruDate: ts("2026-08-01 00:00:00"), externalId: "org/model", externalVersion: "c3d4" })
        // ID07 the model back after a gap of a month
        add({ fromDate: ts("2026-09-01 00:00:00"), externalId: "org/model", externalVersion: "e5f6" })
        // ID05 a future period beside the current one
        add({ fromDate: ts("2027-03-01 00:00:00"), externalId: "org/model-next" })
        // ID01 no id given: the field's default, the next sequenced id; ID08 another registry, fromDate by default
        add({ externalSystemEnumId: "MmesMlflow", externalId: "models:/x/1" }, false)
        const all = rows("IdentDef")
        // the defaults are the database's: read the row back
        const plain = all.find(r => r.externalSystemEnumId == "MmesMlflow")
        const asOf = at => ec.entity.find(E).condition("mathModelDefId", "IdentDef").condition("externalSystemEnumId", "MmesHfHub")
            .conditionDate("fromDate", "thruDate", ts(at)).useCache(false).list()
            .map(r => `${r.externalId}@${r.externalVersion || ""}`).sort().join()
        return {
            seeded: after.length, seededId: after[0].mathModelDefIdentificationId,
            ids: new Set(all.map(r => r.mathModelDefIdentificationId)).size, count: all.length,
            plainId: plain.mathModelDefIdentificationId || "", plainFrom: plain.fromDate != null,
            correctedId: corrected.mathModelDefIdentificationId, correctedFrom: ec.l10n.format(corrected.fromDate, "yyyy-MM-dd"),
            audited: audit.length, identity: audit.length ? String(audit[0].businessIdentityJson || "") : "",
            beforeStart: asOf("2025-11-15 00:00:00"), inFirst: asOf("2026-03-01 00:00:00"),
            atJoin: asOf("2026-07-01 00:00:00"), inGap: asOf("2026-08-15 00:00:00"),
            back: asOf("2026-10-01 00:00:00"), withFuture: asOf("2027-04-01 00:00:00"),
            mlflow: all.filter(r => r.externalSystemEnumId == "MmesMlflow").length
        }
    },
    then(out) {
        out.seeded == 1 && out.seededId == "IdentDefHf"
        out.count == 5 && out.ids == 5
        out.plainId != "" && out.plainId != "IdentDefHf" && out.plainFrom
        out.correctedId == "IdentDefHf" && out.correctedFrom == "2025-12-01"
        out.audited >= 1 && out.identity.includes("IdentDef") && out.identity.includes("MmesHfHub")
        out.beforeStart == "" && out.inFirst == "org/model@a1b2"
        // [from, thru): the instant both periods share belongs to the later one, the earlier has expired (ID06)
        out.atJoin == "org/model@c3d4"
        out.inGap == ""
        out.back == "org/model@e5f6"
        out.withFuture == "org/model-next@,org/model@e5f6"
        out.mlflow == 1
    }
})

feature("the model and the system of an identification are required and never change", {
    allowMessageErrors: true,
    when() {
        const row = ec.entity.find(E).condition("mathModelDefIdentificationId", "IdentDefHf").useCache(false).one()
        const moved = failure(() => { row.mathModelDefId = "TrjPlannerMlp6Dof"; row.update() })
        const row2 = ec.entity.find(E).condition("mathModelDefIdentificationId", "IdentDefHf").useCache(false).one()
        const resystem = failure(() => { row2.externalSystemEnumId = "MmesMlflow"; row2.update() })
        const noModel = failure(() => ec.entity.makeValue(E).setAll({ mathModelDefIdentificationId: "IdentNoDef",
            externalSystemEnumId: "MmesHfHub", externalId: "x" }).create())
        const noSystem = failure(() => ec.entity.makeValue(E).setAll({ mathModelDefIdentificationId: "IdentNoSys",
            mathModelDefId: "IdentDef", externalId: "x" }).create())
        const kept = ec.entity.find(E).condition("mathModelDefIdentificationId", "IdentDefHf").useCache(false).one()
        return { moved, resystem, noModel, noSystem, model: kept.mathModelDefId, system: kept.externalSystemEnumId,
            strays: ec.entity.find(E).condition("mathModelDefIdentificationId", "in", ["IdentNoDef", "IdentNoSys"]).count() }
    },
    then(out) {
        out.moved != null && out.resystem != null && out.noModel != null && out.noSystem != null
        out.model == "IdentDef" && out.system == "MmesHfHub"
        out.strays == 0
    }
})

feature("rows created at once each get their own id", {
    when() {
        // ID10 twenty identifications of one definition written one after the other in one transaction
        for (let i = 0; i < 20; i++) {
            const v = ec.entity.makeValue(E).setAll({ mathModelDefId: "IdentDef", externalSystemEnumId: "MmesWandb",
                fromDate: ts("2026-01-01 00:00:00"), externalId: `p/run-${i}` })
            v.create()
        }
        // the ids the database gave them
        const made = ec.entity.find(E).condition("externalSystemEnumId", "MmesWandb").condition("mathModelDefId", "IdentDef")
            .useCache(false).list().map(r => r.mathModelDefIdentificationId)
        return { made: made.length, distinct: new Set(made).size }
    },
    then(out) {
        out.made == 20 && out.distinct == 20
    }
})

feature("two transactions open at the same time get distinct ids, and a rolled back one leaves nothing", {
    when() {
        // ID10 two threads, each with its own connection and transaction: each writes ten identifications, then holds
        // its transaction open long enough for the other to write too, then commits (thread 0) or rolls back (thread 1)
        const outcomes = parallel(2, (n, a) => {
            login("john.doe")
            ec.artifactExecution.disableAuthz()
            const began = ec.transaction.begin(60)
            const ids = []
            for (let i = 0; i < 10; i++) {
                const v = ec.entity.makeValue(a.entity).setAll({ mathModelDefId: "IdentDef", externalSystemEnumId: "MmesMlflow",
                    fromDate: ec.l10n.parseTimestamp("2026-01-01 00:00:00", "yyyy-MM-dd HH:mm:ss"), externalId: `t${n}/run-${i}` })
                v.create()
                // the id the database gave, read back in this transaction
                ids.push(String(ec.entity.find(a.entity).condition("mathModelDefId", "IdentDef")
                    .condition("externalId", `t${n}/run-${i}`).useCache(false).one().mathModelDefIdentificationId))
            }
            const written = Date.now()
            sleep(1500)
            const ending = Date.now()
            if (n === 0) ec.transaction.commit(began)
            else ec.transaction.rollback(began, "ID10 the second transaction rolls back", null)
            return { ids, written, ending }
        }, { entity: E }, { transaction: false })
        const kept = ec.entity.find(E).condition("mathModelDefId", "IdentDef").condition("externalSystemEnumId", "MmesMlflow")
            .useCache(false).list().map(r => ({ id: String(r.mathModelDefIdentificationId), externalId: r.externalId }))
        const audited = ec.entity.find("moqui.entity.EntityAuditLog").condition("changedEntityName", E)
            .condition("pkPrimaryValue", "in", outcomes[1].ids).useCache(false).count()
        return { outcomes, kept, audited }
    },
    then({ outcomes, kept, audited }) {
        // both transactions were open together: each wrote all its rows before the other ended
        Math.max(outcomes[0].written, outcomes[1].written) < Math.min(outcomes[0].ending, outcomes[1].ending)
        // twenty ids handed out, none twice, even across the two transactions
        new Set(outcomes[0].ids.concat(outcomes[1].ids)).size == 20
        // the committed ten stay, the rolled back ten are gone, with no audit left of them
        kept.length == 10 && kept.every(k => k.externalId.startsWith("t0/"))
        kept.map(k => k.id).sort().join() == outcomes[0].ids.slice().sort().join()
        audited == 0
    }
})
