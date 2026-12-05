/*
 * T2.3: Validate corpus *.expected.xml against the real Moqui entity schema
 * using ec.entity.makeDataLoader().xmlText(xml).list() without writing to DB.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

feature("expected XML goldens parse cleanly via DataLoader without modifying DB", {
    when() {
        const beforeModels = ec.entity.find("moqui.math.MathModel").count()
        const beforeDefs = ec.entity.find("moqui.math.MathModelDef").count()
        const rr = ec.resource.getLocationReference("component://moqui-math/test/math/matrix_product.expected.xml")
        const xml = rr.getText()
        const values = ec.entity.makeDataLoader().xmlText(xml).list()
        const afterModels = ec.entity.find("moqui.math.MathModel").count()
        const afterDefs = ec.entity.find("moqui.math.MathModelDef").count()
        return { values, beforeModels, afterModels, beforeDefs, afterDefs }
    },
    then({ values, beforeModels, afterModels, beforeDefs, afterDefs }) {
        values.length > 0
        beforeModels == afterModels
        beforeDefs == afterDefs
    }
})
