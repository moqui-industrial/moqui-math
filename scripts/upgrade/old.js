/* Stage 1 of rehearse_upgrade.py: the old version stores the old rows and exports them. */
const EXCHANGE = "@EXCHANGE@/"
const ENTITIES = ["ApproximatedFunction", "Vector", "VectorComponent", "Matrix", "MatrixComponent", "Tensor", "TensorElement",
    "ApproximatedFunctionSample", "ParametricPath", "Trajectory", "ParametricPathPoint", "TrajectoryPoint", "MathModelData",
    "ApproximatedFunctionDerivative"].map(e => "moqui.math." + e)
const sql = statement => ec.entity.runSqlStatement("transactional", statement, 5)
const failure = fn => { try { ec.transaction.runRequireNew(60, "upgrade", fn); return null } catch (e) { ec.message.clearErrors(); return String(e) } }

feature("the old version has the old rows, refuses a definition alone, and exports; then its tables are prepared by hand", {
    when() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        const fixture = ec.resource.getLocationText(EXCHANGE + "legacy.xml", false)
        const inFixture = fixture.match(/<moqui\.math\.ApproximatedFunctionDerivative /g).length
        // the fixture's link is of a definition, which this version could not store: here it is of a model
        ec.entity.makeDataLoader().xmlText(fixture.replace('mathModelDataId="LEG_LINK" mathModelDefId="LEG_DEF"', 'mathModelDataId="LEG_LINK" mathModelId="LEG_MODEL"')
            .replace('<moqui.math.MathModelData ', '<moqui.math.MathModel mathModelId="LEG_MODEL" mathModelDefId="LEG_DEF"/>\n    <moqui.math.MathModelData ')).load()
        const column = ec.entity.runSqlStatement("transactional",
            "SELECT is_nullable FROM information_schema.columns WHERE table_name = 'math_model_data' AND column_name = 'math_model_id'", 5)
        const stored = ec.entity.find("moqui.math.ApproximatedFunctionDerivative").count()
        ec.entity.makeDataWriter().entityNames(ENTITIES).file("export.xml")
        // a definition's link, which this version has no field for: the column alone decides
        const refused = failure(() => sql("INSERT INTO math_model_data (math_model_data_id, from_date) VALUES ('UPGRADE_NO_MODEL', now())"))
        const prepare = () => ec.resource.getLocationText(EXCHANGE + "before_load.sql", false).split("\n").filter(x => /^[A-Z]/.test(x)).map(sql)
            .map(r => r.rowsAffected).slice(1).join()
        return { inFixture, stored, column: JSON.stringify(column), refused, first: prepare(), second: prepare() }
    },
    then({ inFixture, stored, column, refused, first, second }) {
        stored == inFixture
        column.includes('"NO"')
        refused.includes("not-null")
        first == "1,1" && second == "1,1"
    }
})
