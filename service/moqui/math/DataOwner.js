/*
 * A MathModelData link has exactly one owner (Language.md 8.6): a definition or a model, and a run's result belongs to
 * a model. Called before the link is written (entity/MathModelData.eecas.xml).
 */

function refuse(template, values) {
    let text = ec.l10n.localize(template)
    for (const [name, value] of Object.entries(values)) text = text.split("${" + name + "}").join(String(value))
    return new Error("E038 " + text)
}

function check({ mathModelDataId, mathModelDefId, mathModelId, generatedByRunId }) {
    const link = mathModelDataId
    if (mathModelDefId && mathModelId) {
        throw refuse("MathModelData ${link}: it has both mathModelDefId ${definition} and mathModelId ${model}: a link has exactly one owner",
            { link, definition: mathModelDefId, model: mathModelId })
    }
    if (!mathModelDefId && !mathModelId) {
        throw refuse("MathModelData ${link}: it has neither mathModelDefId nor mathModelId: a link has exactly one owner", { link })
    }
    if (generatedByRunId && !mathModelId) {
        throw refuse("MathModelData ${link}: the run ${run} generated it and it is not a model's: a result belongs to a model",
            { link, run: generatedByRunId })
    }
}

;({ check })
