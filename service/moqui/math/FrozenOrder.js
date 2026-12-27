/*
 * A frozen order of members (Language.md 11.1) is never changed: an update or a delete of a MathSet_ group, or of one
 * of its members, is refused before it is written (entity/FrozenOrder.eecas.xml). The id is a digest of the set and of
 * its members in order, so another order is another group, never this one changed.
 */

function check(groupId) {
    if (!groupId || !String(groupId).startsWith("MathSet_")) return
    const text = ec.l10n.localize("${group}: it is the order of members that results were stored with, and is never changed")
    throw new Error("E039 " + text.split("${group}").join(String(groupId)))
}

;({ check })
