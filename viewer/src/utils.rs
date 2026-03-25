use winit::keyboard::KeyCode;

#[cfg(not(target_arch = "wasm32"))]
use std::{fmt::Debug, mem::MaybeUninit};

pub fn key_to_num(key: KeyCode) -> Option<u32> {
    match key {
        KeyCode::Digit0 => Some(0),
        KeyCode::Digit1 => Some(1),
        KeyCode::Digit2 => Some(2),
        KeyCode::Digit3 => Some(3),
        KeyCode::Digit4 => Some(4),
        KeyCode::Digit5 => Some(5),
        KeyCode::Digit6 => Some(6),
        KeyCode::Digit7 => Some(7),
        KeyCode::Digit8 => Some(8),
        KeyCode::Digit9 => Some(9),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct RingBuffer<T: Copy> {
    index: usize,
    size: usize,
    container: Box<[MaybeUninit<T>]>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> RingBuffer<T>
where
    T: Copy + Debug,
{
    pub fn new(size: usize) -> Self {
        Self {
            index: 0,
            size: 0,
            container: vec![MaybeUninit::uninit(); size].into_boxed_slice(),
        }
    }

    pub fn push(&mut self, item: T) {
        self.container[self.index] = MaybeUninit::new(item);
        self.index = (self.index + 1) % self.container.len();
        self.size = (self.size + 1).clamp(0, self.container.len());
    }

    pub fn to_vec(&self) -> Vec<T> {
        let start = self
            .index
            .checked_sub(self.size)
            .unwrap_or(self.container.len() - (self.size - self.index));
        self.container
            .iter()
            .cycle()
            .skip(start)
            .take(self.size)
            .map(|c| unsafe { c.assume_init() })
            .collect()
    }
}
