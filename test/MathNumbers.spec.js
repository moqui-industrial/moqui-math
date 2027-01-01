/*
 * R007–R010 (AuditPlan.md, R1) from the JavaScript side: the integer edges of a JS number, decimals, keys that look
 * like numbers or booleans, and values that are not finite, through run#MathModel and back (Language.md 2.3, 8.10).
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

const ECHO = "definition Echo : LinearAlgebra\n  let a ∈ ℝ\n  y ≔ a\n\nmodel num_echo ≔ Echo\n"
const echo = (a) => call(S + "run#MathModel", { text: ECHO, inputs: { a }, outputs: ["y"] }).results.y

function run(text, inputs, outputs) {
    return call(S + "run#MathModel", { text, inputs, outputs }).results
}

feature("a JS number at the integer edges comes back the same, and a digit string past 2⁵³ is refused by name (R007)", {
    when() {
        login("john.doe")
        const given = [9007199254740991, -9007199254740991, 2147483647, -2147483648, 0, 9007199254740994, 0.1]
        return { back: given.map(echo), given, negzero: echo(-0), str: failure(() => echo("9007199254740993")) }
    },
    then({ back, given, negzero, str }) {
        JSON.stringify(back) == JSON.stringify(given)
        // −0 is 0: the engines give no meaning to the sign of zero
        negzero === 0
        str.includes("inputs.a: the whole number 9007199254740993 has no exact binary64 value")
    }
})

feature("a decimal is its nearest binary64 value, the documented contract, not an exact decimal sum (R008)", {
    when() {
        login("john.doe")
        return { c: run("definition D : LinearAlgebra\n  let a = 0.10\n  let b = 0.20\n  c ≔ a + b\n\nmodel num_dec ≔ D\n", {}, ["c"]).c,
            given: run(ECHO, { a: "0.10" }, ["y"]).y }
    },
    then({ c, given }) {
        c === 0.1 + 0.2
        c !== 0.3
        given === 0.1
    }
})

const BOOL = "definition B : LinearAlgebra\n  let b ∈ 𝔹\n  let v ∈ 𝔹^{3}\n  y ≔ 𝟙(b)\n  z ≔ ¬b\n  n ≔ 𝟙(v)\n\nmodel num_bool ≔ B\n"

feature("a datum in 𝔹 takes 0 and 1 or false and true, and a string that looks like a boolean is refused by name (R009)", {
    when() {
        login("john.doe")
        const with_ = (b) => run(BOOL, { b, v: [true, false, 1] }, ["y", "z", "n"])
        const refused = {}
        for (const [k, b] of Object.entries({ Y: "Y", N: "N", t: "true", empty: "" })) refused[k] = failure(() => with_(b))
        return { t: with_(true), f: with_(false), one: with_(1), zero: with_(0), refused, nul: failure(() => with_(null)) }
    },
    then({ t, f, one, zero, refused, nul }) {
        // a boolean result comes back as 0 or 1
        t.y == 1 && t.z == 0 && JSON.stringify(t.n) == "[1,0,1]"
        f.y == 0 && f.z == 1
        JSON.stringify(one) == JSON.stringify(t)
        JSON.stringify(zero) == JSON.stringify(f)
        Object.values(refused).every(e => e != null && e.includes("inputs.b"))
        nul != null
    }
})

const KEYS = "definition K : LinearAlgebra\n  let I be a set\n  let v ∈ ℝ^I\n  s ≔ Σ_{i∈I} v_i\n\nmodel num_keys ≔ K\n"

feature("members that look like numbers or booleans stay names, distinct, and a member without a name is E006 (R009)", {
    when() {
        login("john.doe")
        return {
            s: run(KEYS, { I: ["00017", "17", "0", "false", "Y", "N"], v: { "00017": 1, "17": 2, "0": 4, "false": 8, "Y": 16, "N": 32 } }, ["s"]).s,
            empty: failure(() => run(KEYS, { I: ["a", ""], v: [1, 2] }, ["s"])),
            dup: failure(() => run(KEYS, { I: ["17", "17"], v: [1, 2] }, ["s"]))
        }
    },
    then({ s, empty, dup }) {
        // each member read by its own name: 1 + 2 + 4 + 8 + 16 + 32
        s == 63
        empty.includes("E006") && empty.includes("I: a member without a name")
        dup.includes("E006") && dup.includes("I: 17 repeated")
    }
})

feature("NaN and ∞ given are passed on, an operation that cannot take them refuses them, and ∞ as a bound stays valid (R010)", {
    when() {
        login("john.doe")
        const LIN = "definition L : LinearAlgebra\n  let A ∈ ℝ^{2×2}\n  let b ∈ ℝ^{2}\n  x ≔ A \\ b\n\nmodel num_lin ≔ L\n"
        const INT = "definition I : LinearAlgebra, Analysis\n  let t ∈ ℝ\n  q ≔ ∫_0^∞ e^{−t} dt\n\nmodel num_int ≔ I\n"
        return { nan: String(echo("NaN")), inf: String(echo("inf")), sum: String(run(KEYS, { I: ["a", "b"], v: ["NaN", 1] }, ["s"]).s),
            lin: failure(() => run(LIN, { A: [[1, 0], ["NaN", 1]], b: [1, 1] }, ["x"])),
            q: run(INT, {}, ["q"]).q }
    },
    then({ nan, inf, sum, lin, q }) {
        nan == "NaN" && inf == "Infinity" && sum == "NaN"
        lin != null && /E0(14|23|26|32|34)/.test(lin)
        Math.abs(q - 1) < 1e-8
    }
})
