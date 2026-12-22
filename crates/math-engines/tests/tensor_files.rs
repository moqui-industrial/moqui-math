//! The files of a tensor are read exactly or refused, never changed in silence (docs/Usage.md). The bytes are built
//! here by the NumPy format (NEP 1) and by the safetensors one; the header of `by_columns` is the one that
//! `numpy.save` writes of the transpose of `[[1, 2, 3], [4, 5, 6]]`.

use math_engines::tensor::{TensorData, read_npy, read_safetensors, read_safetensors_tensor, write_typed_npy};

fn npy(descr: &str, fortran: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let header = format!("{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': {shape}, }}\n");
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out.extend(data);
    out
}

fn f8(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i8(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn safetensors(dtype: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let header = format!(
        "{{\"t\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[0,{}]}}}}",
        data.len()
    );
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    out.extend(data);
    out
}

#[test]
fn an_array_stored_by_columns_keeps_its_elements_in_their_places() {
    let by_columns = read_npy(&npy("<f8", "True", "(3, 2)", &f8(&[1., 2., 3., 4., 5., 6.]))).unwrap();
    assert_eq!(by_columns.shape, [3, 2]);
    assert_eq!(by_columns.data, [1., 4., 2., 5., 3., 6.]);
    // three axes: element [i, j, k] is at i + 2 j + 6 k
    let stored: Vec<f64> = (0..24).map(f64::from).collect();
    let t = read_npy(&npy("<f8", "True", "(2, 3, 4)", &f8(&stored))).unwrap();
    for (i, j, k) in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, 3)] {
        assert_eq!(
            t.data[i * 12 + j * 4 + k],
            (i + 2 * j + 6 * k) as f64,
            "[{i}, {j}, {k}]"
        );
    }
    let row = read_npy(&npy("<f8", "True", "(3,)", &f8(&[1., 2., 3.]))).unwrap();
    assert_eq!(row.data, [1., 2., 3.]);
}

#[test]
fn a_whole_number_that_is_not_an_f64_is_refused() {
    let limit = 1i64 << 53;
    let read = |v: i64| {
        let bytes = i8(&[v]);
        let npy = read_npy(&npy("<i8", "False", "(1,)", &bytes)).map(|t| t.data[0]);
        let safe = read_safetensors_tensor(&safetensors("I64", "[1]", &bytes), "t").map(|t| t.data[0]);
        assert_eq!(npy.is_ok(), safe.is_ok(), "{v}");
        npy
    };
    for v in [limit - 1, limit, limit + 2, 1 << 62, i64::MIN] {
        assert_eq!(read(v).unwrap() as i128, i128::from(v));
        let negative = v.saturating_neg();
        if negative != i64::MAX {
            assert_eq!(read(negative).unwrap() as i128, i128::from(negative));
        }
    }
    for v in [limit + 1, i64::MAX] {
        for v in [v, -v] {
            let error = read(v).unwrap_err();
            assert!(error.contains(&v.to_string()), "{error}");
        }
    }
}

#[test]
fn a_whole_number_written_as_int64_is_read_back() {
    let x = [
        9007199254740991.,
        9007199254740992.,
        9007199254740994.,
        -9007199254740992.,
    ];
    let t = TensorData::new(vec![4], x.to_vec()).unwrap();
    let (bytes, _) = write_typed_npy(&t, "DtInt64").unwrap();
    assert_eq!(read_npy(&bytes).unwrap(), t);
}

#[test]
fn a_file_that_does_not_hold_its_shape_is_refused() {
    let one = f8(&[1.]);
    let refused = |name: &str, shape: &str, data: &[u8]| {
        assert!(read_npy(&npy("<f8", "False", shape, data)).is_err(), "{name}");
    };
    refused("truncated", "(2,)", &f8(&[1., 2.])[..15]);
    refused("bytes after the data", "(1,)", &f8(&[1., 2.])[..12]);
    refused(
        "a product above usize, 1 when it wraps",
        "(4294967297, 18446744069414584321)",
        &one,
    );
    refused("a size that is no number", "(1, x)", &one);
    refused("a negative size", "(1, -1)", &one);
    assert!(read_npy(&npy("<f8", "Maybe", "(1,)", &one)).is_err(), "order");
    assert!(read_npy(&npy(">f8", "False", "(1,)", &one)).is_err(), "big-endian");
    // half a complex number in `<c16`
    for dtype in [">c8", "<c16", "<u8", "<i2"] {
        assert!(read_npy(&npy(dtype, "False", "(1,)", &one)).is_err(), "{dtype}");
    }
    for shape in ["[1,-1]", "[1,\"x\"]", "[4294967297,18446744069414584321]"] {
        assert!(read_safetensors(&safetensors("F64", shape, &one)).is_err(), "{shape}");
        assert!(
            read_safetensors_tensor(&safetensors("F64", shape, &one), "t").is_err(),
            "{shape}"
        );
    }
    assert!(TensorData::new(vec![4294967297, 18446744069414584321], vec![1.]).is_err());
}
