-- Once, on an existing database, before the seed of this version is loaded (docs/DefinitionOwnership.md). Another run changes nothing.
-- A definition has links without a model.
ALTER TABLE math_model_data ALTER COLUMN math_model_id DROP NOT NULL;
-- The two grants of the seed had a generated id: a second load took them for new grants and refused the whole file.
UPDATE user_group_permission SET user_group_permission_id = 'MATH_UGP_ADMIN_RUN' WHERE user_group_id = 'ADMIN' AND user_permission_id = 'MATH_MODEL_RUN' AND extract(epoch FROM from_date) = 0;
UPDATE user_group_permission SET user_group_permission_id = 'MATH_UGP_ADMIN_EDIT' WHERE user_group_id = 'ADMIN' AND user_permission_id = 'MATH_MODEL_EDIT' AND extract(epoch FROM from_date) = 0;
