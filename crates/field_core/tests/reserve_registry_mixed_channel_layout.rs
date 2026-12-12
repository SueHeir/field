use field_core::prelude::*;

#[derive(FieldData)]
struct State {
    #[forward]
    velocity: Vec<[f64; 2]>,
    #[reverse]
    residual: Vec<f64>,
    local: Vec<f64>,
}

#[derive(FieldData)]
struct ForwardOnly {
    #[forward]
    values: Vec<[f64; 3]>,
}

#[derive(FieldData)]
struct ReverseOnly {
    #[reverse]
    values: Vec<[f64; 2]>,
}

#[derive(FieldData)]
struct Correction {
    #[reverse]
    flux: Vec<[f64; 4]>,
    #[forward]
    weight: Vec<f64>,
}

fn registry() -> FieldRegistry {
    let mut registry = FieldRegistry::new();
    registry.register(State {
        velocity: vec![[11., 12.], [21., 22.]],
        residual: vec![31., 41.],
        local: vec![91., 92.],
    });
    registry.register(ForwardOnly {
        values: vec![[13., 14., 15.], [23., 24., 25.]],
    });
    registry.register(ReverseOnly {
        values: vec![[32., 33.], [42., 43.]],
    });
    registry.register(Correction {
        flux: vec![[34., 35., 36., 37.], [44., 45., 46., 47.]],
        weight: vec![16., 26.],
    });
    registry
}

#[test]
fn pack_appends_cell_frames_in_participating_store_order() {
    let registry = registry();
    assert_eq!(registry.forward_size(), 6);
    assert_eq!(registry.reverse_size(), 7);

    let mut forward = vec![-1., -2.];
    let mut reverse = vec![-3., -4.];
    for cell in [1, 0] {
        registry.pack_forward_all(cell, &mut forward);
        registry.pack_reverse_all(cell, &mut reverse);
    }
    assert_eq!(
        forward,
        [-1., -2., 21., 22., 23., 24., 25., 26., 11., 12., 13., 14., 15., 16.]
    );
    assert_eq!(
        reverse,
        [-3., -4., 41., 42., 43., 44., 45., 46., 47., 31., 32., 33., 34., 35., 36., 37.]
    );
}

#[test]
fn forward_overwrites_only_selected_columns_and_cell() {
    let registry = registry();
    let frame = [101., 102., 103., 104., 105., 106., -999.];
    assert_eq!(registry.unpack_forward_all(1, &frame), 6);

    let state = registry.get::<State>().unwrap();
    let correction = registry.get::<Correction>().unwrap();
    assert_eq!(state.velocity, [[11., 12.], [101., 102.]]);
    assert_eq!(
        registry.get::<ForwardOnly>().unwrap().values,
        [[13., 14., 15.], [103., 104., 105.]]
    );
    assert_eq!(correction.weight, [16., 106.]);

    assert_eq!(state.local, [91., 92.]);
    assert_eq!(state.residual, [31., 41.]);
    assert_eq!(
        registry.get::<ReverseOnly>().unwrap().values,
        [[32., 33.], [42., 43.]]
    );
    assert_eq!(
        correction.flux,
        [[34., 35., 36., 37.], [44., 45., 46., 47.]]
    );
}

#[test]
fn reverse_adds_each_contribution_only_to_selected_columns_and_cell() {
    let registry = registry();
    let first = [1., 2., 3., 4., 5., 6., 7., -998.];
    let second = [-11., 12., -13., 14., -15., 16., -17., -997.];
    assert_eq!(registry.unpack_reverse_all(1, &first), 7);
    assert_eq!(registry.get::<State>().unwrap().residual, [31., 42.]);
    assert_eq!(
        registry.get::<ReverseOnly>().unwrap().values,
        [[32., 33.], [44., 46.]]
    );
    assert_eq!(
        registry.get::<Correction>().unwrap().flux,
        [[34., 35., 36., 37.], [48., 50., 52., 54.]]
    );

    assert_eq!(registry.unpack_reverse_all(1, &second), 7);
    let state = registry.get::<State>().unwrap();
    let correction = registry.get::<Correction>().unwrap();
    assert_eq!(state.residual, [31., 31.]);
    assert_eq!(
        registry.get::<ReverseOnly>().unwrap().values,
        [[32., 33.], [56., 33.]]
    );
    assert_eq!(
        correction.flux,
        [[34., 35., 36., 37.], [62., 35., 68., 37.]]
    );

    assert_eq!(state.local, [91., 92.]);
    assert_eq!(state.velocity, [[11., 12.], [21., 22.]]);
    assert_eq!(
        registry.get::<ForwardOnly>().unwrap().values,
        [[13., 14., 15.], [23., 24., 25.]]
    );
    assert_eq!(correction.weight, [16., 26.]);
}
