// Rust translation of sjson-cpp.
// Copyright (c) 2017 Nicholas Frechette, Cody Jones, and sjson-cpp contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! SJSON parser, ported from [sjson-cpp](https://github.com/nfrechette/sjson-cpp) (`sjson/parser.h`).
//!
//! SJSON is the simplified JSON that ACL uses for raw clips: keys need no quotes, `=` replaces `:`,
//! commas between object members are optional, and comments are allowed.
//!
//! The parser reads the input in order, as the C++ parser does: each `read_*` call expects a given
//! key or value at the current position. Strings are returned as views into the input: they do not
//! own the memory, and nothing within them is unescaped.

use core::fmt;

/// The reasons a parse can fail (`sjson::ParserError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ParserErrorKind {
    None = 0,
    InputTruncated,
    OpeningBraceExpected,
    ClosingBraceExpected,
    EqualSignExpected,
    OpeningBracketExpected,
    ClosingBracketExpected,
    CommaExpected,
    CommentBeginsIncorrectly,
    CannotUseQuotationMarkInUnquotedString,
    KeyExpected,
    IncorrectKey,
    TrueOrFalseExpected,
    QuotationMarkExpected,
    NumberExpected,
    NumberIsTooLong,
    InvalidNumber,
    NumberCouldNotBeConverted,
    UnexpectedContentAtEnd,
}

impl ParserErrorKind {
    pub const fn description(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::InputTruncated => "The file ended sooner than expected",
            Self::OpeningBraceExpected => "An opening { is expected here",
            Self::ClosingBraceExpected => "A closing } is expected here",
            Self::EqualSignExpected => "An equal sign is expected here",
            Self::OpeningBracketExpected => "An opening [ is expected here",
            Self::ClosingBracketExpected => "A closing ] is expected here",
            Self::CommaExpected => "A comma is expected here",
            Self::CommentBeginsIncorrectly => "Comments must start with either // or /*",
            Self::CannotUseQuotationMarkInUnquotedString => {
                "Quotation marks cannot be used in unquoted strings"
            }
            Self::KeyExpected => "The name of a key is expected here",
            Self::IncorrectKey => "A different key is expected here",
            Self::TrueOrFalseExpected => "Only the literals true or false are allowed here",
            Self::QuotationMarkExpected => "A quotation mark is expected here",
            Self::NumberExpected => "A number is expected here",
            Self::NumberIsTooLong => "The number is too long; increase Parser::MAX_NUMBER_LENGTH",
            Self::InvalidNumber => "This number has an invalid format",
            Self::NumberCouldNotBeConverted => "This number could not be converted",
            Self::UnexpectedContentAtEnd => "There should not be any more content in this file",
        }
    }
}

/// A parse error and where it happened (`sjson::ParserError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParserError {
    pub kind: ParserErrorKind,
    pub line: u32,
    pub column: u32,
}

impl Default for ParserError {
    fn default() -> Self {
        Self {
            kind: ParserErrorKind::None,
            line: 0,
            column: 0,
        }
    }
}

impl fmt::Display for ParserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (line {}, column {})",
            self.kind.description(),
            self.line,
            self.column
        )
    }
}

/// The position of a parser, to try a read and go back (`sjson::ParserState`).
#[derive(Clone, Copy, Debug)]
pub struct ParserState {
    offset: usize,
    line: u32,
    column: u32,
    symbol: u8,
    error: ParserError,
}

impl ParserState {
    fn new(input: &[u8]) -> Self {
        Self {
            offset: 0,
            line: 1,
            column: 1,
            symbol: input.first().copied().unwrap_or(0),
            error: ParserError::default(),
        }
    }
}

/// Numbers this long or longer are refused, as in C++ (`k_max_number_length`).
const MAX_NUMBER_LENGTH: usize = 64;

/// `std::isspace` in the "C" locale.
const fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r')
}

/// An SJSON parser over a byte buffer (`sjson::Parser`).
///
/// The `read_*` functions fail on a `null` value (e.g. `foo = null`), the `try_read_*` functions
/// give the default value for it. On any other failure, the `try_*` functions restore the state
/// prior to the parsing attempt.
pub struct Parser<'a> {
    input: &'a [u8],
    state: ParserState,
}

impl<'a> Parser<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        let mut parser = Self {
            input,
            state: ParserState::new(input),
        };
        parser.skip_bom();
        parser
    }

    pub fn object_begins(&mut self) -> bool {
        self.read_symbol(b'{', ParserErrorKind::OpeningBraceExpected)
    }

    pub fn object_begins_named(&mut self, having_name: &str) -> bool {
        self.read_key(having_name) && self.read_equal_sign() && self.object_begins()
    }

    pub fn object_ends(&mut self) -> bool {
        self.read_symbol(b'}', ParserErrorKind::ClosingBraceExpected)
    }

    pub fn try_object_begins(&mut self, having_name: &str) -> bool {
        let s = self.save_state();
        if !self.object_begins_named(having_name) {
            self.restore_state(s);
            return false;
        }
        true
    }

    pub fn try_object_ends(&mut self) -> bool {
        let s = self.save_state();
        if !self.object_ends() {
            self.restore_state(s);
            return false;
        }
        true
    }

    pub fn array_begins(&mut self) -> bool {
        self.read_symbol(b'[', ParserErrorKind::OpeningBracketExpected)
    }

    pub fn array_begins_named(&mut self, having_name: &str) -> bool {
        self.read_key(having_name) && self.read_equal_sign() && self.array_begins()
    }

    pub fn array_ends(&mut self) -> bool {
        self.read_symbol(b']', ParserErrorKind::ClosingBracketExpected)
    }

    pub fn try_array_begins(&mut self, having_name: &str) -> bool {
        let s = self.save_state();
        if !self.array_begins_named(having_name) {
            self.restore_state(s);
            return false;
        }
        true
    }

    pub fn try_array_ends(&mut self) -> bool {
        let s = self.save_state();
        if !self.array_ends() {
            self.restore_state(s);
            return false;
        }
        true
    }

    /// `read(key, StringView&)`.
    ///
    /// The string returned is a raw view of the SJSON buffer. Anything escaped within is thus
    /// returned as-is. Only the start/end quote is stripped from the returned string, e.g.:
    ///
    /// ```text
    /// some_key = "this is an \"escaped\" string within another string"
    ///       start ^                                             end ^
    /// ```
    pub fn read_str(&mut self, key: &str) -> Option<&'a [u8]> {
        if self.read_key(key) && self.read_equal_sign() {
            self.read_string()
        } else {
            None
        }
    }

    /// `read(key, double&)`.
    pub fn read_f64(&mut self, key: &str) -> Option<f64> {
        if self.read_key(key) && self.read_equal_sign() {
            self.read_double()
        } else {
            None
        }
    }

    /// `read(key, float&)`.
    pub fn read_f32(&mut self, key: &str) -> Option<f32> {
        if self.read_key(key) && self.read_equal_sign() {
            self.read_float()
        } else {
            None
        }
    }

    /// `read(key, uint32_t&)`.
    pub fn read_u32(&mut self, key: &str) -> Option<u32> {
        if self.read_key(key) && self.read_equal_sign() {
            self.read_unsigned(u64::from(u32::MAX)).map(|v| v as u32)
        } else {
            None
        }
    }

    /// `try_read(key, StringView&, default)`: the value and true, or the default and false when the
    /// key is absent or null.
    pub fn try_read_str(&mut self, key: &str, default_value: &'a [u8]) -> (&'a [u8], bool) {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                return (default_value, false);
            }
            if let Some(value) = self.read_string() {
                return (value, true);
            }
        }
        self.restore_state(s);
        (default_value, false)
    }

    /// `try_read(key, bool&, default)`.
    pub fn try_read_bool(&mut self, key: &str, default_value: bool) -> (bool, bool) {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                return (default_value, false);
            }
            if let Some(value) = self.read_bool() {
                return (value, true);
            }
        }
        self.restore_state(s);
        (default_value, false)
    }

    /// `try_read(key, double&, default)`.
    pub fn try_read_f64(&mut self, key: &str, default_value: f64) -> (f64, bool) {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                return (default_value, false);
            }
            if let Some(value) = self.read_double() {
                return (value, true);
            }
        }
        self.restore_state(s);
        (default_value, false)
    }

    /// `try_read(key, float&, default)`.
    pub fn try_read_f32(&mut self, key: &str, default_value: f32) -> (f32, bool) {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                return (default_value, false);
            }
            if let Some(value) = self.read_float() {
                return (value, true);
            }
        }
        self.restore_state(s);
        (default_value, false)
    }

    /// `try_read(key, uint32_t&, default)`.
    pub fn try_read_u32(&mut self, key: &str, default_value: u32) -> (u32, bool) {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                return (default_value, false);
            }
            if let Some(value) = self.read_unsigned(u64::from(u32::MAX)) {
                return (value as u32, true);
            }
        }
        self.restore_state(s);
        (default_value, false)
    }

    /// `try_read(key, double*, num_elements, default)`. On failure, every value is the default.
    pub fn try_read_f64_array(
        &mut self,
        key: &str,
        values: &mut [f64],
        default_value: f64,
    ) -> bool {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                values.fill(default_value);
                return false;
            }
            if self.read_opening_bracket()
                && self.read_f64_values(values)
                && self.read_closing_bracket()
            {
                return true;
            }
        }
        self.restore_state(s);
        values.fill(default_value);
        false
    }

    /// `try_read(key, StringView*, num_elements, default)`. On failure, every value is the default.
    pub fn try_read_str_array(
        &mut self,
        key: &str,
        values: &mut [&'a [u8]],
        default_value: &'a [u8],
    ) -> bool {
        let s = self.save_state();
        if self.read_key(key) && self.read_equal_sign() {
            if self.try_read_null() {
                values.fill(default_value);
                return false;
            }
            if self.read_opening_bracket()
                && self.read_str_values(values)
                && self.read_closing_bracket()
            {
                return true;
            }
        }
        self.restore_state(s);
        values.fill(default_value);
        false
    }

    /// `read(double*, num_elements)`: comma separated numbers.
    pub fn read_f64_values(&mut self, values: &mut [f64]) -> bool {
        let num_elements = values.len();
        for (i, value) in values.iter_mut().enumerate() {
            match self.read_double() {
                Some(v) => *value = v,
                None => return false,
            }
            if i + 1 < num_elements && !self.read_comma() {
                return false;
            }
        }
        true
    }

    /// `read(StringView*, num_elements)`: comma separated strings.
    pub fn read_str_values(&mut self, values: &mut [&'a [u8]]) -> bool {
        let num_elements = values.len();
        for (i, value) in values.iter_mut().enumerate() {
            match self.read_string() {
                Some(v) => *value = v,
                None => return false,
            }
            if i + 1 < num_elements && !self.read_comma() {
                return false;
            }
        }
        true
    }

    pub fn read_comma(&mut self) -> bool {
        self.read_symbol(b',', ParserErrorKind::CommaExpected)
    }

    pub fn remainder_is_comments_and_whitespace(&mut self) -> bool {
        if !self.skip_comments_and_whitespace() {
            return false;
        }
        if !self.eof() {
            self.set_error(ParserErrorKind::UnexpectedContentAtEnd);
            return false;
        }
        true
    }

    pub fn skip_comments_and_whitespace(&mut self) -> bool {
        loop {
            if self.eof() {
                return true;
            }
            if is_space(self.state.symbol) {
                self.advance();
                continue;
            }
            if self.state.symbol == b'/' {
                self.advance();
                if !self.read_comment() {
                    return false;
                }
                continue;
            }
            return true;
        }
    }

    /// The current line and column.
    pub const fn position(&self) -> (u32, u32) {
        (self.state.line, self.state.column)
    }

    pub const fn eof(&self) -> bool {
        self.state.offset >= self.input.len()
    }

    pub const fn error(&self) -> ParserError {
        self.state.error
    }

    pub fn is_valid(&self) -> bool {
        self.state.error.kind == ParserErrorKind::None
    }

    pub const fn save_state(&self) -> ParserState {
        self.state
    }

    pub const fn restore_state(&mut self, s: ParserState) {
        self.state = s;
    }

    pub fn reset_state(&mut self) {
        self.state = ParserState::new(self.input);
    }

    fn read_equal_sign(&mut self) -> bool {
        self.read_symbol(b'=', ParserErrorKind::EqualSignExpected)
    }

    fn read_opening_bracket(&mut self) -> bool {
        self.read_symbol(b'[', ParserErrorKind::OpeningBracketExpected)
    }

    fn read_closing_bracket(&mut self) -> bool {
        self.read_symbol(b']', ParserErrorKind::ClosingBracketExpected)
    }

    fn read_symbol(&mut self, expected: u8, reason_if_other_found: ParserErrorKind) -> bool {
        if !self.skip_comments_and_whitespace_fail_if_eof() {
            return false;
        }
        if self.state.symbol == expected {
            self.advance();
            return true;
        }
        self.set_error(reason_if_other_found);
        false
    }

    /// This function assumes that the first `/` character has already been consumed, e.g.:
    ///
    /// ```text
    ///         //        or   /*
    /// symbol:  ^              ^
    /// ```
    fn read_comment(&mut self) -> bool {
        if self.eof() {
            self.set_error(ParserErrorKind::InputTruncated);
            return false;
        }
        if self.state.symbol == b'/' {
            while !self.eof() && self.state.symbol != b'\n' {
                self.advance();
            }
            true
        } else if self.state.symbol == b'*' {
            self.advance();
            let mut was_asterisk = false;
            loop {
                if self.eof() {
                    self.set_error(ParserErrorKind::InputTruncated);
                    return false;
                } else if self.state.symbol == b'*' {
                    self.advance();
                    was_asterisk = true;
                } else if was_asterisk && self.state.symbol == b'/' {
                    self.advance();
                    return true;
                } else {
                    self.advance();
                    was_asterisk = false;
                }
            }
        } else {
            self.set_error(ParserErrorKind::CommentBeginsIncorrectly);
            false
        }
    }

    fn read_key(&mut self, having_name: &str) -> bool {
        if !self.skip_comments_and_whitespace_fail_if_eof() {
            return false;
        }
        let start_of_key = self.save_state();
        let actual = if self.state.symbol == b'"' {
            self.read_string()
        } else {
            self.read_unquoted_key()
        };
        let Some(actual) = actual else {
            return false;
        };
        if actual != having_name.as_bytes() {
            self.restore_state(start_of_key);
            self.set_error(ParserErrorKind::IncorrectKey);
            return false;
        }
        true
    }

    /// The value returned is a raw view of the SJSON buffer. Nothing is unescaped: escaped
    /// quotation marks will remain, escaped unicode sequences will remain, etc. It is the
    /// responsibility of the caller to handle this in a meaningful way.
    fn read_string(&mut self) -> Option<&'a [u8]> {
        if !self.skip_comments_and_whitespace_fail_if_eof() {
            return None;
        }
        if self.state.symbol != b'"' {
            self.set_error(ParserErrorKind::QuotationMarkExpected);
            return None;
        }
        self.advance();
        let start_offset = self.state.offset;
        let end_offset;
        loop {
            if self.eof() {
                self.set_error(ParserErrorKind::InputTruncated);
                return None;
            }
            if self.state.symbol == b'"' {
                end_offset = self.state.offset;
                self.advance();
                break;
            }
            if self.state.symbol == b'\\' {
                // Strings are returned as slices of the input, so escape sequences cannot be
                // un-escaped. Assume the escape sequence is valid and skip over it.
                self.advance();
                if self.state.symbol == b'u' {
                    // An escaped unicode character, skip the `u` and the 4 bytes that follow
                    for _ in 0..5 {
                        self.advance();
                    }
                } else {
                    self.advance();
                }
            } else {
                self.advance();
            }
        }
        self.input.get(start_offset..end_offset)
    }

    /// Unquoted keys do not support escaped unicode literals or any form of escaping, e.g.
    /// `foo_\u0066_bar = "this is an invalid key"`.
    fn read_unquoted_key(&mut self) -> Option<&'a [u8]> {
        if self.eof() {
            self.set_error(ParserErrorKind::InputTruncated);
            return None;
        }
        let start_offset = self.state.offset;
        let end_offset;
        loop {
            if self.eof() {
                self.set_error(ParserErrorKind::InputTruncated);
                return None;
            }
            if self.state.symbol == b'"' {
                self.set_error(ParserErrorKind::CannotUseQuotationMarkInUnquotedString);
                return None;
            }
            if self.state.symbol == b'=' {
                if self.state.offset == start_offset {
                    self.set_error(ParserErrorKind::KeyExpected);
                    return None;
                }
                end_offset = self.state.offset;
                break;
            }
            if is_space(self.state.symbol) {
                end_offset = self.state.offset;
                self.advance();
                break;
            }
            self.advance();
        }
        self.input.get(start_offset..end_offset)
    }

    /// Matches `literal` at the current position, advancing over each matched symbol.
    fn match_literal(&mut self, literal: &[u8]) -> bool {
        for &c in literal {
            if self.state.symbol != c || !self.advance() {
                return false;
            }
        }
        true
    }

    fn read_bool(&mut self) -> Option<bool> {
        if !self.skip_comments_and_whitespace_fail_if_eof() {
            return None;
        }
        let start_of_literal = self.save_state();
        if self.state.symbol == b't' {
            self.advance();
            if self.match_literal(b"rue") {
                return Some(true);
            }
        } else if self.state.symbol == b'f' {
            self.advance();
            if self.match_literal(b"alse") {
                return Some(false);
            }
        }
        self.restore_state(start_of_literal);
        self.set_error(ParserErrorKind::TrueOrFalseExpected);
        None
    }

    /// `read_double(&value, nullptr)`: `strtod`.
    pub fn read_double(&mut self) -> Option<f64> {
        match self.read_number()? {
            Number::Special(value) => Some(value),
            Number::Text(text) => {
                // Rust parsing is correctly rounded, as `strtod` is with the UCRT and glibc
                let value = core::str::from_utf8(text)
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok());
                if value.is_none() {
                    self.set_error(ParserErrorKind::NumberCouldNotBeConverted);
                }
                value
            }
        }
    }

    /// `read_double(nullptr, &value)`: `strtof`.
    pub fn read_float(&mut self) -> Option<f32> {
        match self.read_number()? {
            Number::Special(value) => Some(value as f32),
            Number::Text(text) => {
                // Parses to f32 directly, as `strtof` does: no double rounding through f64
                let value = core::str::from_utf8(text)
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok());
                if value.is_none() {
                    self.set_error(ParserErrorKind::NumberCouldNotBeConverted);
                }
                value
            }
        }
    }

    /// The text of a number, or the value of `"nan"`, `"inf"` and `"-inf"`.
    fn read_number(&mut self) -> Option<Number<'a>> {
        if !self.skip_comments_and_whitespace_fail_if_eof() {
            return None;
        }
        let start_offset = self.state.offset;
        if self.state.symbol == b'"' {
            self.advance();
            if self.state.symbol == b'n' && self.advance() {
                if self.match_literal(b"an\"") {
                    return Some(Number::Special(f64::NAN));
                }
            } else if self.state.symbol == b'-' && self.advance() {
                if self.match_literal(b"inf\"") {
                    return Some(Number::Special(f64::NEG_INFINITY));
                }
            } else if self.match_literal(b"inf\"") {
                return Some(Number::Special(f64::INFINITY));
            }
            self.set_error(ParserErrorKind::NumberExpected);
            return None;
        }

        if self.state.symbol == b'-' {
            self.advance();
        }
        if self.state.symbol == b'0' {
            self.advance();
        } else if self.state.symbol.is_ascii_digit() {
            while self.state.symbol.is_ascii_digit() {
                self.advance();
            }
        } else {
            self.set_error(ParserErrorKind::NumberExpected);
            return None;
        }
        if self.state.symbol == b'.' {
            self.advance();
            while self.state.symbol.is_ascii_digit() {
                self.advance();
            }
        }
        if self.state.symbol == b'e' || self.state.symbol == b'E' {
            self.advance();
            if self.state.symbol == b'+' || self.state.symbol == b'-' {
                self.advance();
            } else if !self.state.symbol.is_ascii_digit() {
                self.set_error(ParserErrorKind::InvalidNumber);
                return None;
            }
            while self.state.symbol.is_ascii_digit() {
                self.advance();
            }
        }

        let length = self.state.offset - start_offset;
        if length >= MAX_NUMBER_LENGTH {
            self.set_error(ParserErrorKind::NumberIsTooLong);
            return None;
        }
        self.input
            .get(start_offset..self.state.offset)
            .map(Number::Text)
    }

    /// An unsigned integer in decimal, octal (`0` prefix) or hexadecimal (`0x` prefix), at most `max`.
    fn read_unsigned(&mut self, max: u64) -> Option<u64> {
        if !self.skip_comments_and_whitespace_fail_if_eof() {
            return None;
        }
        let start_offset = self.state.offset;
        let mut base = 10;
        if self.state.symbol == b'-' {
            self.advance();
        }
        if self.state.symbol == b'0' {
            self.advance();
            if self.state.symbol == b'x' || self.state.symbol == b'X' {
                self.advance();
                base = 16;
                while self.state.symbol.is_ascii_hexdigit() {
                    self.advance();
                }
            } else {
                base = 8;
                while self.state.symbol.is_ascii_digit() {
                    self.advance();
                }
            }
        } else if self.state.symbol.is_ascii_digit() {
            while self.state.symbol.is_ascii_digit() {
                self.advance();
            }
        } else {
            self.set_error(ParserErrorKind::NumberExpected);
            return None;
        }
        if self.state.symbol == b'.' {
            self.set_error(ParserErrorKind::NumberExpected);
            return None;
        }
        let length = self.state.offset - start_offset;
        if length >= MAX_NUMBER_LENGTH {
            self.set_error(ParserErrorKind::NumberIsTooLong);
            return None;
        }
        let text = self
            .input
            .get(start_offset..self.state.offset)
            .unwrap_or_default();
        match parse_strtoull(text, base) {
            Some(value) if value <= max => Some(value),
            _ => {
                self.set_error(ParserErrorKind::NumberCouldNotBeConverted);
                None
            }
        }
    }

    /// Attempts to read a `null` literal.
    ///
    /// Returns true on success and the state is advanced, otherwise the state remains unchanged and
    /// the function returns false.
    fn try_read_null(&mut self) -> bool {
        let old_state = self.save_state();
        self.skip_comments_and_whitespace();
        if self.state.symbol == b'n' {
            self.advance();
            if self.match_literal(b"ull") {
                return true;
            }
        }
        self.restore_state(old_state);
        false
    }

    fn skip_comments_and_whitespace_fail_if_eof(&mut self) -> bool {
        if !self.skip_comments_and_whitespace() {
            return false;
        }
        if self.eof() {
            self.set_error(ParserErrorKind::InputTruncated);
            return false;
        }
        true
    }

    fn skip_bom(&mut self) {
        let initial_state = self.save_state();
        if !self.match_literal(&[0xEF, 0xBB, 0xBF]) {
            self.restore_state(initial_state);
        }
    }

    fn advance(&mut self) -> bool {
        if self.eof() {
            return false;
        }
        self.state.offset += 1;
        if self.eof() {
            self.state.symbol = 0;
        } else {
            self.state.symbol = self.input.get(self.state.offset).copied().unwrap_or(0);
            if self.state.symbol == b'\n' {
                self.state.line += 1;
                self.state.column = 1;
            } else {
                self.state.column += 1;
            }
        }
        true
    }

    const fn set_error(&mut self, kind: ParserErrorKind) {
        self.state.error = ParserError {
            kind,
            line: self.state.line,
            column: self.state.column,
        };
    }
}

enum Number<'a> {
    Text(&'a [u8]),
    Special(f64),
}

/// `strtoull` over the whole text: an optional `-` (which negates modulo 2^64, as in C), the `0x`
/// prefix in base 16, and digits. Returns `None` when a symbol is not a digit of the base or the
/// value does not fit in 64 bits.
fn parse_strtoull(text: &[u8], base: u32) -> Option<u64> {
    let (negative, digits) = match text.split_first() {
        Some((b'-', rest)) => (true, rest),
        _ => (false, text),
    };
    let digits = if base == 16 {
        digits.get(2..).unwrap_or_default()
    } else {
        digits
    };
    if digits.is_empty() && base == 16 {
        // `0x` alone: strtoull reads the 0 and stops at the x
        return None;
    }
    let mut value: u64 = 0;
    for &c in digits {
        let digit = char::from(c).to_digit(base)?;
        value = value
            .checked_mul(u64::from(base))?
            .checked_add(u64::from(digit))?;
    }
    Some(if negative {
        value.wrapping_neg()
    } else {
        value
    })
}

/// `strtoull(text, nullptr, 16)` as the clip reader uses it on binary exact values.
///
/// It skips leading white
/// space, an optional sign and `0x` prefix, then as many hexadecimal digits as there are.
/// The value saturates at `u64::MAX` on overflow.
pub fn parse_hex_prefix(text: &[u8]) -> u64 {
    let mut rest = text;
    while let Some((&c, tail)) = rest.split_first() {
        if !is_space(c) {
            break;
        }
        rest = tail;
    }
    let mut negative = false;
    if let Some((&c, tail)) = rest.split_first()
        && (c == b'+' || c == b'-')
    {
        negative = c == b'-';
        rest = tail;
    }
    if rest.first() == Some(&b'0')
        && matches!(rest.get(1), Some(b'x' | b'X'))
        && rest.get(2).is_some_and(u8::is_ascii_hexdigit)
    {
        rest = rest.get(2..).unwrap_or_default();
    }
    let mut value: u64 = 0;
    let mut overflow = false;
    for &c in rest {
        let Some(digit) = char::from(c).to_digit(16) else {
            break;
        };
        match value
            .checked_mul(16)
            .and_then(|v| v.checked_add(u64::from(digit)))
        {
            Some(v) => value = v,
            None => overflow = true,
        }
    }
    if overflow {
        u64::MAX
    } else if negative {
        value.wrapping_neg()
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_objects_and_values() {
        let input = b"version = 5\n// comment\nclip = { name = \"abc\" /* block */ num_samples = 3, rate = 30.5 }\n";
        let mut parser = Parser::new(input);
        assert_eq!(parser.read_u32("version"), Some(5), "version");
        assert!(parser.object_begins_named("clip"), "clip");
        assert_eq!(parser.try_read_str("name", b"").0, b"abc", "name");
        assert_eq!(parser.read_f64("num_samples"), Some(3.0), "num_samples");
        assert!(parser.read_comma(), "comma");
        assert_eq!(parser.try_read_f64("missing", 7.0), (7.0, false), "missing");
        assert_eq!(parser.read_f32("rate"), Some(30.5), "rate");
        assert!(parser.object_ends(), "end");
        assert!(parser.remainder_is_comments_and_whitespace(), "remainder");
    }

    #[test]
    fn reads_arrays_and_special_numbers() {
        let input = b"a = [ 1, -2.5e1, \"inf\", \"-inf\" ] b = null";
        let mut parser = Parser::new(input);
        let mut values = [0.0; 4];
        assert!(parser.try_read_f64_array("a", &mut values, 0.0), "array");
        assert_eq!(
            values,
            [1.0, -25.0, f64::INFINITY, f64::NEG_INFINITY],
            "values"
        );
        assert_eq!(parser.try_read_f64("b", 3.0), (3.0, false), "null");
    }

    #[test]
    fn reports_errors_with_position() {
        let mut parser = Parser::new(b"version = 1\nclip = [");
        assert_eq!(parser.read_u32("version"), Some(1), "version");
        assert!(!parser.object_begins_named("clip"), "not an object");
        let error = parser.error();
        assert_eq!(error.kind, ParserErrorKind::OpeningBraceExpected, "kind");
        // As in C++, the newline itself is column 1 of the next line
        assert_eq!((error.line, error.column), (2, 9), "position");
    }

    #[test]
    fn integers_follow_strtoull() {
        let mut parser = Parser::new(b"a = 0x1F b = 010 c = 4294967296");
        assert_eq!(parser.read_u32("a"), Some(31), "hex");
        assert_eq!(parser.read_u32("b"), Some(8), "octal");
        assert_eq!(parser.read_u32("c"), None, "too large");
        assert_eq!(parse_hex_prefix(b"3f800000"), 0x3f80_0000, "hex prefix");
        assert_eq!(
            parse_hex_prefix(b"12zz"),
            0x12,
            "stops at the first non digit"
        );
    }
}
