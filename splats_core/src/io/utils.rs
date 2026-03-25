use cgmath::BaseFloat;

pub fn sh_deg_from_num_coefs(n: u32) -> Option<u32> {
    let sqrt = (n as f32).sqrt();
    if sqrt.fract() != 0. {
        return None;
    }
    return Some((sqrt as u32) - 1);
}

pub fn build_cov<T: BaseFloat>(rot: cgmath::Quaternion<T>, scale: cgmath::Vector3<T>) -> [T; 6] {
    use cgmath::{Matrix, Matrix3, SquareMatrix};
    let r = Matrix3::from(rot);
    let s = Matrix3::from_diagonal(scale);

    let l = r * s;

    let m = l * l.transpose();

    return [m[0][0], m[0][1], m[0][2], m[1][1], m[1][2], m[2][2]];
}

pub fn sigmoid(x: f32) -> f32 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        x.exp() / (1. + x.exp())
    }
}
