/*
 * T7.4: Regression spec that checks get#ProviderStatus and explicitly skips
 * when the external worker / LibTorch is not installed (never passes silently).
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

feature("linear-relu via worker LibTorch (skips cleanly if worker not installed)", {
    when() {
        login("john.doe")
        const st = call("moqui.math.MathServices.get#ProviderStatus", {})
        if (!st.workerStatus.engines.includes("MmsmLibTorch")) {
            skip("moqui-math-worker / LibTorch not installed in this environment")
        }
        return { st }
    },
    then({ st }) {
        st.workerStatus.status == "installato"
    }
})
