// Rust translation of sjson-cpp.
// Copyright (c) 2017 Nicholas Frechette, Cody Jones, and sjson-cpp contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! SJSON writer, ported from [sjson-cpp](https://github.com/nfrechette/sjson-cpp) (`sjson/writer.h`).
//!
//! sjson-cpp is MIT licensed:
//! Copyright (c) 2018 Nicholas Frechette, Cody Jones, and sjson-cpp contributors.
//!
//! The output is byte for byte the output of the C++ writer: tabs for indentation, `\r\n` line
//! terminators, and doubles printed with `%.17g`. The C++ closures that fill nested objects and
//! arrays are closures here too; they return the errors of the output.

use alloc::format;
use core::fmt;

/// The line terminator of every line (`sjson::k_line_terminator`).
///
/// As in C++, we assume that the SJSON files we generate can be shared between various operating
/// systems and having the most conservative line ending is safer.
pub const LINE_TERMINATOR: &str = "\r\n";

/// Writes `value` as `printf("%.17g")` does with a correctly rounded C library.
fn write_g17(out: &mut dyn fmt::Write, value: f64) -> fmt::Result {
    const PRECISION: i32 = 17;
    if value == 0.0 {
        return out.write_str(if value.is_sign_negative() { "-0" } else { "0" });
    }
    // 17 significant digits in scientific form: the exponent after rounding
    let scientific = format!("{:.*e}", (PRECISION - 1) as usize, value);
    // A finite float in scientific form always has an exponent
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..PRECISION).contains(&exponent) {
        // Fixed form with 17 significant digits, without the trailing zeros
        let fixed = format!("{:.*}", (PRECISION - 1 - exponent) as usize, value);
        let fixed = if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.')
        } else {
            &fixed
        };
        out.write_str(fixed)
    } else {
        let mantissa = if mantissa.contains('.') {
            mantissa.trim_end_matches('0').trim_end_matches('.')
        } else {
            mantissa
        };
        let sign = if exponent < 0 { '-' } else { '+' };
        write!(out, "{mantissa}e{sign}{:02}", exponent.unsigned_abs())
    }
}

/// Writes a double as the C++ writer does: NaN and infinities are strings.
fn write_double(out: &mut dyn fmt::Write, value: f64) -> fmt::Result {
    if value.is_nan() {
        out.write_str("\"nan\"")
    } else if value.is_infinite() {
        out.write_str(if value < 0.0 { "\"-inf\"" } else { "\"inf\"" })
    } else {
        write_g17(out, value)
    }
}

fn write_indentation(out: &mut dyn fmt::Write, indent_level: u32) -> fmt::Result {
    for _ in 0..indent_level {
        out.write_str("\t")?;
    }
    Ok(())
}

/// The members of an SJSON object (`sjson::ObjectWriter`); at the root, the file
/// (`sjson::Writer`).
///
/// Each member is a line: `key = value`.
pub struct ObjectWriter<'a> {
    stream: &'a mut dyn fmt::Write,
    indent_level: u32,
}

impl<'a> ObjectWriter<'a> {
    /// The root object of a file, which has no braces (`sjson::Writer`).
    pub fn new(stream: &'a mut dyn fmt::Write) -> Self {
        Self {
            stream,
            indent_level: 0,
        }
    }

    fn write_key(&mut self, key: &str) -> fmt::Result {
        write_indentation(self.stream, self.indent_level)?;
        self.stream.write_str(key)?;
        self.stream.write_str(" = ")
    }

    /// `insert(key, const char*)`: the value between quotation marks, as is.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn insert_str(&mut self, key: &str, value: impl fmt::Display) -> fmt::Result {
        self.write_key(key)?;
        write!(self.stream, "\"{value}\"{LINE_TERMINATOR}")
    }

    /// `insert(key, bool)`.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn insert_bool(&mut self, key: &str, value: bool) -> fmt::Result {
        self.write_key(key)?;
        self.stream
            .write_str(if value { "true" } else { "false" })?;
        self.stream.write_str(LINE_TERMINATOR)
    }

    /// `insert(key, double)`: `%.17g`, or a string for NaN and infinities. Floats are written
    /// as doubles.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn insert_f64(&mut self, key: &str, value: f64) -> fmt::Result {
        self.write_key(key)?;
        write_double(self.stream, value)?;
        self.stream.write_str(LINE_TERMINATOR)
    }

    /// `insert(key, int64_t)` and the smaller signed integers.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn insert_i64(&mut self, key: &str, value: i64) -> fmt::Result {
        self.write_key(key)?;
        write!(self.stream, "{value}{LINE_TERMINATOR}")
    }

    /// `insert(key, uint64_t)` and the smaller unsigned integers.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn insert_u64(&mut self, key: &str, value: u64) -> fmt::Result {
        self.write_key(key)?;
        write!(self.stream, "{value}{LINE_TERMINATOR}")
    }

    /// `insert(key, writer_fun)` with an `ObjectWriter`: a nested object, one member per line.
    ///
    /// # Errors
    /// The errors of the output, and those of `writer_fun`.
    pub fn insert_object(
        &mut self,
        key: &str,
        writer_fun: impl FnOnce(&mut ObjectWriter<'_>) -> fmt::Result,
    ) -> fmt::Result {
        self.write_key(key)?;
        self.stream.write_str("{")?;
        self.stream.write_str(LINE_TERMINATOR)?;
        writer_fun(&mut ObjectWriter {
            stream: &mut *self.stream,
            indent_level: self.indent_level + 1,
        })?;
        write_indentation(self.stream, self.indent_level)?;
        self.stream.write_str("}")?;
        self.stream.write_str(LINE_TERMINATOR)
    }

    /// `insert(key, writer_fun)` with an `ArrayWriter`: a nested array.
    ///
    /// # Errors
    /// The errors of the output, and those of `writer_fun`.
    pub fn insert_array(
        &mut self,
        key: &str,
        writer_fun: impl FnOnce(&mut ArrayWriter<'_>) -> fmt::Result,
    ) -> fmt::Result {
        self.write_key(key)?;
        self.stream.write_str("[ ")?;
        let mut array_writer = ArrayWriter::new(&mut *self.stream, self.indent_level + 1);
        writer_fun(&mut array_writer)?;
        if array_writer.is_newline {
            write_indentation(self.stream, self.indent_level)?;
            self.stream.write_str("]")?;
        } else {
            self.stream.write_str(" ]")?;
        }
        self.stream.write_str(LINE_TERMINATOR)
    }

    /// `insert_newline`: an empty line.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn insert_newline(&mut self) -> fmt::Result {
        self.stream.write_str(LINE_TERMINATOR)
    }
}

/// The values of an SJSON array (`sjson::ArrayWriter`).
///
/// Values on the same line are separated with commas; nested objects go on their own lines.
pub struct ArrayWriter<'a> {
    stream: &'a mut dyn fmt::Write,
    indent_level: u32,
    is_empty: bool,
    is_newline: bool,
}

impl<'a> ArrayWriter<'a> {
    fn new(stream: &'a mut dyn fmt::Write, indent_level: u32) -> Self {
        Self {
            stream,
            indent_level,
            is_empty: true,
            is_newline: false,
        }
    }

    /// The separator before a value on the current line, or the indentation of a new line.
    fn begin_value(&mut self) -> fmt::Result {
        if !self.is_empty && !self.is_newline {
            self.stream.write_str(", ")?;
        }
        if self.is_newline {
            write_indentation(self.stream, self.indent_level)?;
        }
        Ok(())
    }

    const fn end_value(&mut self) {
        self.is_empty = false;
        self.is_newline = false;
    }

    /// `push(const char*)`: the value between quotation marks, as is.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn push_str(&mut self, value: impl fmt::Display) -> fmt::Result {
        self.begin_value()?;
        write!(self.stream, "\"{value}\"")?;
        self.end_value();
        Ok(())
    }

    /// `push(bool)`.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn push_bool(&mut self, value: bool) -> fmt::Result {
        self.begin_value()?;
        self.stream
            .write_str(if value { "true" } else { "false" })?;
        self.end_value();
        Ok(())
    }

    /// `push(double)`: `%.17g`, or a string for NaN and infinities. Floats are written as
    /// doubles.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn push_f64(&mut self, value: f64) -> fmt::Result {
        self.begin_value()?;
        write_double(self.stream, value)?;
        self.end_value();
        Ok(())
    }

    /// `push(int64_t)` and the smaller signed integers.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn push_i64(&mut self, value: i64) -> fmt::Result {
        self.begin_value()?;
        write!(self.stream, "{value}")?;
        self.end_value();
        Ok(())
    }

    /// `push(uint64_t)` and the smaller unsigned integers.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn push_u64(&mut self, value: u64) -> fmt::Result {
        self.begin_value()?;
        write!(self.stream, "{value}")?;
        self.end_value();
        Ok(())
    }

    /// `push(writer_fun)` with an `ObjectWriter`: a nested object on its own lines.
    ///
    /// # Errors
    /// The errors of the output, and those of `writer_fun`.
    pub fn push_object(
        &mut self,
        writer_fun: impl FnOnce(&mut ObjectWriter<'_>) -> fmt::Result,
    ) -> fmt::Result {
        if !self.is_empty && !self.is_newline {
            self.stream.write_str(",")?;
            self.stream.write_str(LINE_TERMINATOR)?;
        } else if self.is_empty {
            self.stream.write_str(LINE_TERMINATOR)?;
        }
        write_indentation(self.stream, self.indent_level)?;
        self.stream.write_str("{")?;
        self.stream.write_str(LINE_TERMINATOR)?;
        writer_fun(&mut ObjectWriter {
            stream: &mut *self.stream,
            indent_level: self.indent_level + 1,
        })?;
        write_indentation(self.stream, self.indent_level)?;
        self.stream.write_str("}")?;
        self.stream.write_str(LINE_TERMINATOR)?;
        self.is_empty = false;
        self.is_newline = true;
        Ok(())
    }

    /// `push(writer_fun)` with an `ArrayWriter`: a nested array on the current line, at the same
    /// indentation level.
    ///
    /// # Errors
    /// The errors of the output, and those of `writer_fun`.
    pub fn push_array(
        &mut self,
        writer_fun: impl FnOnce(&mut ArrayWriter<'_>) -> fmt::Result,
    ) -> fmt::Result {
        self.begin_value()?;
        self.stream.write_str("[ ")?;
        writer_fun(&mut ArrayWriter::new(&mut *self.stream, self.indent_level))?;
        self.stream.write_str(" ]")?;
        self.end_value();
        Ok(())
    }

    /// `push_newline`: ends the current line; the next value is indented on a new line.
    ///
    /// # Errors
    /// The errors of the output.
    pub fn push_newline(&mut self) -> fmt::Result {
        self.stream.write_str(LINE_TERMINATOR)?;
        self.is_newline = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    fn g17(value: f64) -> String {
        let mut out = String::new();
        write_double(&mut out, value).expect("a string never fails");
        out
    }

    #[test]
    fn doubles_follow_printf_g17() {
        assert_eq!(g17(30.0), "30", "integer");
        assert_eq!(g17(-0.0), "-0", "negative zero");
        assert_eq!(g17(0.1), "0.10000000000000001", "17 digits");
        assert_eq!(g17(f64::from(0.1_f32)), "0.10000000149011612", "float");
        assert_eq!(g17(29.97_f32.into()), "29.969999313354492", "rate");
        assert_eq!(g17(1.0e-5), "1.0000000000000001e-05", "small exponent");
        assert_eq!(g17(0.0001), "0.0001", "smallest fixed form");
        assert_eq!(g17(1.0e17), "1e+17", "large exponent");
        assert_eq!(g17(1.0e16), "10000000000000000", "largest fixed form");
        assert_eq!(g17(-1.0e100), "-1e+100", "three digit exponent");
        assert_eq!(g17(f64::NAN), "\"nan\"", "nan");
        assert_eq!(g17(f64::NEG_INFINITY), "\"-inf\"", "-inf");
    }

    #[test]
    fn writes_objects_and_arrays_as_cpp() {
        let mut out = String::new();
        let mut writer = ObjectWriter::new(&mut out);
        writer.insert_u64("version", 6).expect("write");
        writer.insert_newline().expect("write");
        writer
            .insert_object("obj", |w| {
                w.insert_str("name", "a")?;
                w.insert_bool("flag", true)?;
                w.insert_f64("rate", 30.0)
            })
            .expect("write");
        writer
            .insert_array("list", |w| {
                w.push_newline()?;
                w.push_array(|w| {
                    w.push_str("1")?;
                    w.push_array(|w| w.push_i64(-2))
                })?;
                w.push_newline()?;
                w.push_object(|w| w.insert_array("v", |w| w.push_u64(3)))?;
                w.push_newline()
            })
            .expect("write");
        writer.insert_array("empty", |_| Ok(())).expect("write");
        assert_eq!(
            out,
            "version = 6\r\n\r\nobj = {\r\n\tname = \"a\"\r\n\tflag = true\r\n\trate = 30\r\n}\r\n\
             list = [ \r\n\t[ \"1\", [ -2 ] ]\r\n\t{\r\n\t\tv = [ 3 ]\r\n\t}\r\n\r\n]\r\n\
             empty = [  ]\r\n",
            "output"
        );
    }
}
