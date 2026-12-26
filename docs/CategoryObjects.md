# Category objects that refer to records

A `moqui.math.ct.CategoryObject` is an object of a category. It is either a **role**, with no entity, or a
**reference** to one record of any entity: `objectEntityName` and the record's key. Only a reference is read; a
missing record never turns a broken reference into a role (CompositionPlan.md B1).

This page is the contract of reading the record. It is what `resolve#CategoryObject` and `find#CategoryObjects`
(service/moqui/math/CategoryServices.xml, CategoryObjectQuery.js) do. A model reads a projection of the record of a role
through the same service, at each run and with the user of the run (`Body(c)`, Language.md 11.17).

## 1. Who admits an entity

moqui-math names no entity of another component in its code. Each component admits the entities it owns in its own
MoquiConf.xml, under `moqui-math`:

```xml
<moqui-math>
    <object-source name="mantle.party.agreement.AgreementItem" permission="MATH_MODEL_RUN">
        <projection name="title" fields="itemTitle"/>
        <projection name="body" fields="itemText"/>
    </object-source>
</moqui-math>
```

- **name**: the full name of the entity.
- **permission**: the UserPermission the caller holds to read a record of it. Empty means that logging in is
  enough.
- **projection**: a name and the fields it reads. A field of the record is read only through a projection.

The framework merges the confs of the components by the `name` of each `object-source`. So:

- a component never edits the file of another;
- an entity of a component that is not installed is never admitted.

`get#CategoryObjectSources` lists what the merged conf admits.

| Component | Admits |
|---|---|
| moqui-math | `moqui.basic.Enumeration`, `moqui.basic.LocalizedEntityField`, `moqui.basic.StatusFlow`, `moqui.math.GraphVertex`, `moqui.math.ct.CategoryObject`, `moqui.math.MathModel`, `moqui.basic.UomConversion` (factor, offset) |
| mantle-compliance | `Agreement`, `AgreementItem` (title, body), `Product`, `ProductCategory`, `ProductFeature`, `ProductFeatureGroup` |
| moqui-device | `moqui.device.Device` |

A scientist names only an object and a projection that is already admitted. Editing a model never admits an entity, a
field, a query or a service.

## 2. The key

The key is read in the key order of the entity definition, as the framework writes it in `EntityAuditLog`:

- the first field in `objectPkPrimaryValue`;
- the second in `objectPkSecondaryValue`;
- the others in `objectPkRestCombinedValue` as `name:'value',name2:'value2'`. The framework does not escape the
  quotes.

Each value is kept as text: `007` stays `007`, and the key `0` is a key. The rest is parsed as the framework's own
reader does (moqui-tools `split_rest`): each name is looked for where the entity says the next one begins. Each of the
following is refused before any record is read:

- a field missing, out of order, unknown or given twice;
- a field more than the key has, a second value for a key of one field, or a rest value for a key of two fields;
- a value that holds the separator of the next field (`',next:'`), because it can be read two ways.

## 3. Resolving

`resolve#CategoryObject` with `categoryObjectId`, and optionally `categoryId` and `projection`, takes these steps in
order. Each one fails with its own message, and nothing is read before it.

1. **Object.** The object exists. With `categoryId`, it is an object of that category: an object of category A is
   never taken as one of B because the ids match.
2. **Role.** With no entity, the object is a role. The answer has `abstract` true and no record. Asking a role for a
   projection is refused, so a run that needs a value fails rather than computing without it.
3. **Source.** The entity is admitted.
4. **Permission.** The caller holds the permission of the source now. Nothing is remembered between calls: a
   permission taken away is refused at the next call, for this user and for any other. The refusal names the
   permission, never the record, so it does not tell whether the record exists.
5. **Projection.** The projection, if asked, is admitted for the entity, and each of its fields is a field of the
   entity.
6. **Key.** The key is read as in §2.
7. **Read.** One record is read by its key, under the caller's own rights, without the entity cache. A missing record
   is refused.

The answer:

| Field | Holds |
|---|---|
| `record` | the key fields only |
| `value` | the fields of the projection, or nothing |
| `source` | the entity and the projection read: the lineage of the value |
| `provenance` | as before: the parameters and the graph vertices of the object |

`find#CategoryObjects` reads the objects of a category. An object whose entity is not admitted, or whose key cannot be
read, has no `pkMap`, and its `problem` says why. One bad object does not hide the others.

## 4. What a reference is not

- A `ProductCategory` record is not the products in it. The resolver reads the one record; it never runs a membership
  query (MC30).
- A projection is not a snapshot. Freezing the value a run consumed belongs to the run (CompositionPlan.md B2, Freeze),
  and is not part of this contract yet.

## 5. Objects of a synchronization

mantle-compliance materializes objects for its vocabulary hooks and its public articles (`sync#CategoryObjects`,
CategoryObjectSync.js). Each id is a digest of the category and of what the record stands for, written as a JSON
tuple. So the same article synchronized into two categories gives each category its own object, vertex, arrow and edge.

A record found under an id is reused only when it is the same thing of the same category. Anything else there is a
conflict: it is reported, never rewritten. A second synchronization of one category waits on the category row.
`graphVertexIds` limits the vocabulary vertices whose hooks are synchronized.
