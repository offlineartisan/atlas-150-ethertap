//! Manual OSC output for the Tempo bridge. A user must explicitly set a
//! numeric target AND click Send. Project data cannot enable a destination.
use std::{
    io,
    net::{SocketAddr, UdpSocket},
};
pub fn enabled() -> bool {
    std::env::var_os("ATLAS_OSC_TARGET").is_some()
}
pub fn send(bytes: &[u8]) -> io::Result<()> {
    let target = std::env::var("ATLAS_OSC_TARGET").map_err(|_| io::ErrorKind::InvalidInput)?;
    let addr = target
        .parse::<SocketAddr>()
        .map_err(|_| io::ErrorKind::InvalidInput)?;
    if addr.port() == 0
        || addr.ip().is_unspecified()
        || addr.ip().is_multicast()
        || bytes.len() != 24
        || !bytes.starts_with(b"/fx/")
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let sock = UdpSocket::bind(if addr.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    })?;
    sock.set_nonblocking(true)?;
    if sock.send_to(bytes, addr)? == bytes.len() {
        Ok(())
    } else {
        Err(io::ErrorKind::WriteZero.into())
    }
}
