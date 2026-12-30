# Content architecture (BM0 survey, BM6 study)

Where the bytes of a mathematical object live, and which records point to them. Status: **decided on 30 December 2026: nothing changes.**
The seven content entities stay as they are, as mr-mantle keeps `ProductContent`, `OrderContent`, `WorkEffortContent`
and the others beside `RecordContent`; moqui-math does not adopt `RecordContent`. The study of section 4 is kept as the
record of why.

## 1. Three levels

| Level | Responsibility | Records |
|---|---|---|
| Mathematical object | identity, structure, axes | `Vector`, `Matrix`, `Tensor`, `Graph`, `Mesh`, `MathModelDef`, `ApproximatedFunction` |
| Content association | which bytes, in which format, checked how | the `…Content` entities of moqui-math |
| Storage | the bytes themselves | `ResourceFacade` locations: files, `dbresource://`, `ContentBlob` |

## 2. moqui-math today (at 7a9f801)

Seven content entities, each one-to-many from its object:

| Entity | Fields besides id, object, `contentLocation`, `contentTypeEnumId`, `contentDate`, `description`, `userId` |
|---|---|
| `VectorContent` | `contentKey`, `manifestLocation`, `arrayChecksum`, `arrayEncodingEnumId` |
| `MatrixContent` | the same four |
| `TensorContent` | the same four |
| `GraphContent` | none |
| `MeshContent` | none |
| `MathModelDefContent` | `contentHash`, `purposeEnumId` |
| `ParametricPathContent` | none |

- `contentKey` names one array inside a file of several (a `.safetensors` tensor name).
- `manifestLocation` and `arrayChecksum`: `src/contents.rs` reads a model's data files under `data-root`, checks their
  SHA-256 against the manifest and `arrayChecksum` (E020) and their element type against the object (E021).
- `arrayEncodingEnumId` (`TensorArrayEncoding`: JSON, CBOR, MessagePack) and `contentTypeEnumId`
  (`TensorContentType`: Npy, Zarr, Safetensors, ArrowIpc, CBOR, Manifest, Custom).
- The component declares no dependency (`component.xml`), and `math-ir` builds without MR Moqui (R6).

## 3. What MR Moqui and mr-mantle offer

**Framework (`moqui.resource`, `ResourceEntities.xml`):**

- `ContentBlob`: bytes identified by their SHA-256 (`blobId`), stored in chunks (`ContentBlobChunk`) under a storage
  key, written through `ContentBlobUpload`; abandoned uploads are collected by `gc#ContentBlobs`.
- `ProtectedContentUse`: one relying action's immutable version of a blob (`recordEntityName`, `recordId`, purpose,
  audience, retention, `verified`), independent of the working file; it keeps the blob from collection.
- `DbResourceFile` and its history: files in the database behind `dbresource://`.
- Script primitives: `ec.resource.digestBytes`, `digestText`, `digest(location)`.

**mr-mantle (`mantle.record.RecordContent`, `entity/record/RecordEntities.xml`):** it exists in the revision used
(contrary to the plan's survey, which found it only as a proposal). A working attachment to a registered record:
`recordEntityName` and `recordId` (create-only), `contentTypeEnumId`, `contentLocation`, `contentHash` (SHA-256),
`contentSize`, `contentUseId` (a `ProtectedContentUse`), `recordRevision`, `isImmutable`, validity, audience, party
scope, imported evidence status. It has no `contentKey`, no `manifestLocation`, no array encoding; its owner is any
entity by name, so no foreign key holds it to the object.

## 4. Alternatives

| | What changes | For | Against |
|---|---|---|---|
| **A** | Keep the seven entities; store bytes through `ResourceFacade` (files or `ContentBlob`), pinned by `ProtectedContentUse` where a result relies on them | no migration; foreign keys to the object; the array fields stay; no dependency on mr-mantle | seven near-identical entities remain |
| **B** | Replace them with `RecordContent` | one attachment model across the ERP | moqui-math would depend on mr-mantle (it declares none, and `math-ir` is standalone); the array fields (`contentKey`, `manifestLocation`, `arrayEncodingEnumId`) have no place; no foreign key to the object |
| **C** | `RecordContent` for generic attachments of mathematical objects (documents, images, reports); the specialized entities for computational arrays | each record where its meaning is | two ways to attach, a rule needed for which is which |

**Decision: no change.** The seven entities stay; bytes keep going through `ResourceFacade` as today. The checks
that BM6 had planned on a running server (owner keys, content types, checksums and manifests, `contentKey`, partial
reads, authorization, collection of unused blobs) are not needed for it.

## 5. The boolean buffers

A boolean array in the form of docs/BooleanBufferContract.md is a `VectorContent`,
`MatrixContent` or `TensorContent` like any other: `contentLocation` the payload, `manifestLocation` the manifest,
`arrayChecksum` the payload's SHA-256, `arrayEncodingEnumId` a value for the packed boolean encoding (BM5, to add to
`TensorArrayEncoding`).
