-- Which coefficients differ between the two reactors of test/math/cstr_m83.math, on the tables of the entities.
-- Positions are stored from 0 and shown from 1. Run by test/MathCases.spec.js.
WITH cells AS (
  SELECT m.math_model_id AS model, v.row_index AS r, v.col_index AS c, v.real_value AS x
  FROM math_model m
  JOIN math_model_data l ON l.math_model_id = m.math_model_id AND l.purpose_enum_id = 'MmdpModelParams'
  JOIN matrix b ON b.matrix_id = l.matrix_id
  JOIN matrix a ON a.matrix_id = b.parent_matrix_id
  JOIN matrix_component v ON v.matrix_id = b.matrix_id
  WHERE m.math_model_def_id = 'CstrModes' AND a.symbol = 'H'
)
SELECT s.r + 1 AS row_of_h, s.c + 1 AS column_of_h, s.x AS small, g.x AS large
FROM cells s JOIN cells g ON s.r = g.r AND s.c = g.c
WHERE s.model = 'cstr100' AND g.model = 'cstr5000' AND s.x <> g.x
ORDER BY s.r, s.c
