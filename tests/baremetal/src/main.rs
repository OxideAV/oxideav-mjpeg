//! The smallest complete user of the streaming core on a machine with
//! nothing but memory: bytes come from a memory-mapped port, bands go
//! to another, the work buffer is a `static`.

#![no_std]
#![no_main]

use core::ptr::{read_volatile, write_volatile};

use oxideav_mjpeg::stream::{ByteSource, Decoder, Flow, Options, Scale, memory_needed};

/// Where this imaginary machine keeps its devices.
const FILE_PORT: *const u8 = 0x1000_0000 as *const u8;
const FILE_LEFT: *const u32 = 0x1000_0004 as *const u32;
const PIXEL_PORT: *mut u8 = 0x1000_0008 as *mut u8;
const STATUS_PORT: *mut u32 = 0x1000_000C as *mut u32;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

/// The file, one byte per read of the port.
struct Port;

impl ByteSource for Port {
    type Error = ();

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> {
        // SAFETY: device registers of the imaginary machine.
        let left = unsafe { read_volatile(FILE_LEFT) } as usize;
        let n = left.min(buf.len());
        for b in &mut buf[..n] {
            *b = unsafe { read_volatile(FILE_PORT) };
        }
        Ok(n)
    }
}

/// 1 MiB of work memory.
static mut WORK: [u8; 1 << 20] = [0; 1 << 20];

fn show(preview: bool) -> u32 {
    // SAFETY: single-threaded; the only reference to `WORK`.
    let work = unsafe { &mut *core::ptr::addr_of_mut!(WORK) };
    let mut decoder = Decoder::new(Port);
    let Ok(header) = decoder.read_header() else {
        return 1;
    };
    let options = if preview {
        Options::dc_only()
    } else {
        Options::new(Scale::for_target(
            header.width(),
            header.height(),
            1280,
            720,
        ))
        .with_preview_pass(true)
    };
    let need = memory_needed(&header, &options);
    if need > work.len() {
        return 2;
    }
    let result = decoder.decode(&options, &mut work[..need], |band| {
        for row in 0..band.rows as usize {
            for &sample in &band.y[row * band.y_stride..][..band.width as usize] {
                // SAFETY: device register.
                unsafe { write_volatile(PIXEL_PORT, sample) };
            }
        }
        for plane in [band.cb, band.cr] {
            for row in 0..band.c_rows as usize {
                for &sample in &plane[row * band.c_stride..][..band.c_width as usize] {
                    // SAFETY: device register.
                    unsafe { write_volatile(PIXEL_PORT, sample) };
                }
            }
        }
        Flow::Continue
    });
    if result.is_ok() { 0 } else { 3 }
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let status = show(true) | show(false) << 8;
    // SAFETY: device register.
    unsafe { write_volatile(STATUS_PORT, status) };
    loop {}
}
