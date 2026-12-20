//! Expression IR and batch evaluator for Python field functions.
//!
//! The Python side lowers a supported subset of a function's AST into the
//! JSON IR parsed here. Evaluation is deterministic `f64` math and mirrors
//! NumPy broadcasting for scalars and one-dimensional row vectors.

use std::cell::RefCell;
use std::collections::HashMap;

use serde_json::Value as Json;

const MAX_COLUMNS: usize = 4;

thread_local! {
    static FAST_SCRATCH: RefCell<FastScratch> = const {
        RefCell::new(FastScratch {
            arena: Vec::new(),
            values: Vec::new(),
        })
    };
}

/// A batch value. Element-wise operations broadcast scalars to vectors.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Scalar(f64),
    Vector(Vec<f64>),
    Columns(Vec<Vec<f64>>),
}

impl Value {
    fn len_hint(&self) -> Option<usize> {
        match self {
            Value::Scalar(_) => None,
            Value::Vector(v) => Some(v.len()),
            Value::Columns(cols) => cols.first().map(Vec::len),
        }
    }

    fn scalar(&self) -> Result<f64, String> {
        match self {
            Value::Scalar(v) => Ok(*v),
            _ => Err("expected a scalar value".to_string()),
        }
    }

    /// Flatten a vector or a column matrix. A scalar is repeated `rows` times.
    pub fn into_flat(self, rows: usize) -> Result<Vec<f64>, String> {
        match self {
            Value::Scalar(v) => Ok(vec![v; rows]),
            Value::Vector(v) => Ok(v),
            Value::Columns(cols) => {
                let n = cols.first().map_or(rows, Vec::len);
                let mut out = Vec::with_capacity(n * cols.len());
                for row in 0..n {
                    for col in &cols {
                        out.push(col[row]);
                    }
                }
                Ok(out)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum BinKind {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Copy, Debug)]
enum UnKind {
    Neg,
    Pos,
    Not,
}

#[derive(Clone, Debug)]
struct Expr {
    op: String,
    value: f64,
    name: String,
    index: usize,
    kind: String,
    a: Option<Box<Expr>>,
    b: Option<Box<Expr>>,
    c: Option<Box<Expr>>,
    args: Vec<Expr>,
}

impl Expr {
    fn parse(json: &Json) -> Result<Self, String> {
        let obj = json
            .as_object()
            .ok_or("expression node must be an object")?;
        let op = obj
            .get("op")
            .and_then(Json::as_str)
            .ok_or("expression node needs a string 'op'")?
            .to_string();
        let value = obj.get("v").and_then(Json::as_f64).unwrap_or(0.0);
        let name = obj
            .get("name")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let index = obj.get("index").and_then(Json::as_u64).unwrap_or(0) as usize;
        let kind = obj
            .get("kind")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let parse_opt = |key: &str| -> Result<Option<Box<Expr>>, String> {
            match obj.get(key) {
                Some(node) => Ok(Some(Box::new(Expr::parse(node)?))),
                None => Ok(None),
            }
        };
        let mut args = Vec::new();
        if let Some(items) = obj.get("args").and_then(Json::as_array) {
            for item in items {
                args.push(Expr::parse(item)?);
            }
        }
        Ok(Expr {
            op,
            value,
            name,
            index,
            kind,
            a: parse_opt("a")?,
            b: parse_opt("b")?,
            c: parse_opt("c")?,
            args,
        })
    }

    fn eval(&self, env: &[(String, Value)], bindings: &[f64]) -> Result<Value, String> {
        match self.op.as_str() {
            "const" => Ok(Value::Scalar(self.value)),
            "var" => env
                .iter()
                .rev()
                .find(|(name, _)| *name == self.name)
                .map(|(_, value)| value.clone())
                .ok_or_else(|| format!("unknown variable '{}'", self.name)),
            "binding" => bindings
                .get(self.index)
                .copied()
                .map(Value::Scalar)
                .ok_or_else(|| format!("binding index {} is out of range", self.index)),
            "column" => {
                let value = match &self.a {
                    Some(operand) => operand.eval(env, bindings)?,
                    None => env
                        .iter()
                        .rev()
                        .find(|(name, _)| *name == self.name)
                        .map(|(_, value)| value.clone())
                        .ok_or_else(|| format!("unknown variable '{}'", self.name))?,
                };
                match value {
                    Value::Columns(cols) => {
                        let len = cols.len();
                        let index = if self.index < len {
                            self.index
                        } else {
                            return Err(format!(
                                "column index {} is out of range for width {}",
                                self.index, len
                            ));
                        };
                        Ok(Value::Vector(cols[index].clone()))
                    }
                    Value::Vector(values) => values
                        .get(self.index)
                        .copied()
                        .map(Value::Scalar)
                        .ok_or("vector index is out of range".to_string()),
                    Value::Scalar(_) => Err("cannot index a scalar".to_string()),
                }
            }
            "stack" => {
                let mut values = Vec::with_capacity(self.args.len());
                let mut expected = 0usize;
                for item in &self.args {
                    let value = item.eval(env, bindings)?;
                    match &value {
                        Value::Vector(vector) => expected = expected.max(vector.len()),
                        Value::Scalar(_) => {}
                        Value::Columns(_) => {
                            return Err("stack on a column matrix is not supported".to_string());
                        }
                    }
                    values.push(value);
                }
                let mut cols = Vec::with_capacity(values.len());
                for value in values {
                    match value {
                        Value::Vector(vector) => {
                            if vector.len() != expected {
                                return Err("stack items must have the same length".to_string());
                            }
                            cols.push(vector);
                        }
                        // A scalar item broadcasts to the other item lengths.
                        Value::Scalar(v) => cols.push(vec![v; expected.max(1)]),
                        Value::Columns(_) => unreachable!(),
                    }
                }
                Ok(Value::Columns(cols))
            }
            "bin" => {
                let a = self
                    .a
                    .as_ref()
                    .ok_or("binary node needs 'a'")?
                    .eval(env, bindings)?;
                let b = self
                    .b
                    .as_ref()
                    .ok_or("binary node needs 'b'")?
                    .eval(env, bindings)?;
                let kind = match self.kind.as_str() {
                    "+" => BinKind::Add,
                    "-" => BinKind::Sub,
                    "*" => BinKind::Mul,
                    "/" => BinKind::Div,
                    "**" => BinKind::Pow,
                    "%" => BinKind::Mod,
                    "<" => BinKind::Lt,
                    "<=" => BinKind::Le,
                    ">" => BinKind::Gt,
                    ">=" => BinKind::Ge,
                    "==" => BinKind::Eq,
                    "!=" => BinKind::Ne,
                    other => return Err(format!("unknown binary operator '{other}'")),
                };
                elementwise_binary(&a, &b, &kind)
            }
            "un" => {
                let a = self
                    .a
                    .as_ref()
                    .ok_or("unary node needs 'a'")?
                    .eval(env, bindings)?;
                let kind = match self.kind.as_str() {
                    "-" => UnKind::Neg,
                    "+" => UnKind::Pos,
                    "not" => UnKind::Not,
                    other => return Err(format!("unknown unary operator '{other}'")),
                };
                map_unary(&a, &kind)
            }
            "bool" => {
                let a = self
                    .a
                    .as_ref()
                    .ok_or("bool node needs 'a'")?
                    .eval(env, bindings)?;
                let b = self
                    .b
                    .as_ref()
                    .ok_or("bool node needs 'b'")?
                    .eval(env, bindings)?;
                let is_and = match self.kind.as_str() {
                    "and" => true,
                    "or" => false,
                    other => return Err(format!("unknown boolean operator '{other}'")),
                };
                elementwise_where_bool(&a, &b, is_and)
            }
            "where" => {
                let cond = self
                    .a
                    .as_ref()
                    .ok_or("where node needs 'a'")?
                    .eval(env, bindings)?;
                let yes = self
                    .b
                    .as_ref()
                    .ok_or("where node needs 'b'")?
                    .eval(env, bindings)?;
                let no = self
                    .c
                    .as_ref()
                    .ok_or("where node needs 'c'")?
                    .eval(env, bindings)?;
                elementwise_where(&cond, &yes, &no)
            }
            "call" => {
                let mut args = Vec::with_capacity(self.args.len());
                for arg in &self.args {
                    args.push(arg.eval(env, bindings)?);
                }
                evaluate_call(&self.name, &args)
            }
            other => Err(format!("unknown expression op '{other}'")),
        }
    }
}

fn binary_op(kind: &BinKind, a: f64, b: f64) -> f64 {
    match kind {
        BinKind::Add => a + b,
        BinKind::Sub => a - b,
        BinKind::Mul => a * b,
        BinKind::Div => a / b,
        BinKind::Pow => a.powf(b),
        BinKind::Mod => floored_mod(a, b),
        BinKind::Lt => f64::from(a < b),
        BinKind::Le => f64::from(a <= b),
        BinKind::Gt => f64::from(a > b),
        BinKind::Ge => f64::from(a >= b),
        BinKind::Eq => f64::from(a == b),
        BinKind::Ne => f64::from(a != b),
    }
}

/// Python/NumPy `%`: the remainder takes the sign of the divisor, unlike
/// Rust's `%`, which takes the sign of the dividend.
fn floored_mod(a: f64, b: f64) -> f64 {
    let remainder = a % b;
    if remainder != 0.0 && (remainder < 0.0) != (b < 0.0) {
        remainder + b
    } else {
        remainder
    }
}

/// NumPy `minimum`/`maximum` propagate NaN, while `f64::min`/`max` return the
/// other operand.
fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn elementwise_binary(a: &Value, b: &Value, kind: &BinKind) -> Result<Value, String> {
    combine_elementwise(a, b, |x, y| binary_op(kind, x, y))
}

fn apply_elementwise(a: &Value, op: impl Fn(f64) -> f64) -> Result<Value, String> {
    match a {
        Value::Scalar(v) => Ok(Value::Scalar(op(*v))),
        Value::Vector(values) => Ok(Value::Vector(values.iter().map(|&v| op(v)).collect())),
        Value::Columns(cols) => Ok(Value::Columns(
            cols.iter()
                .map(|col| col.iter().map(|&v| op(v)).collect())
                .collect(),
        )),
    }
}

/// Combines two values element by element, broadcasting a scalar against a
/// vector or a column matrix, and matching vectors or column matrices of the
/// same shape. This is the subset of NumPy broadcasting the IR can produce.
fn combine_elementwise(
    a: &Value,
    b: &Value,
    op: impl Fn(f64, f64) -> f64,
) -> Result<Value, String> {
    match (a, b) {
        (Value::Scalar(x), Value::Scalar(y)) => Ok(Value::Scalar(op(*x, *y))),
        (Value::Vector(x), Value::Vector(y)) => {
            if x.len() != y.len() {
                return Err(format!("shape mismatch: {} vs {}", x.len(), y.len()));
            }
            Ok(Value::Vector(
                x.iter().zip(y).map(|(&x, &y)| op(x, y)).collect(),
            ))
        }
        (Value::Vector(x), Value::Scalar(y)) => {
            Ok(Value::Vector(x.iter().map(|&x| op(x, *y)).collect()))
        }
        (Value::Scalar(x), Value::Vector(y)) => {
            Ok(Value::Vector(y.iter().map(|&y| op(*x, y)).collect()))
        }
        (Value::Columns(x), Value::Columns(y)) => {
            if x.len() != y.len() {
                return Err(format!(
                    "shape mismatch: {} vs {} columns",
                    x.len(),
                    y.len()
                ));
            }
            let mut out = Vec::with_capacity(x.len());
            for (left, right) in x.iter().zip(y) {
                if left.len() != right.len() {
                    return Err(format!("shape mismatch: {} vs {}", left.len(), right.len()));
                }
                out.push(left.iter().zip(right).map(|(&x, &y)| op(x, y)).collect());
            }
            Ok(Value::Columns(out))
        }
        (Value::Columns(x), Value::Scalar(y)) => Ok(Value::Columns(
            x.iter()
                .map(|col| col.iter().map(|&x| op(x, *y)).collect())
                .collect(),
        )),
        (Value::Scalar(x), Value::Columns(y)) => Ok(Value::Columns(
            y.iter()
                .map(|col| col.iter().map(|&y| op(*x, y)).collect())
                .collect(),
        )),
        _ => Err("unsupported operand shape for an element-wise operation".to_string()),
    }
}

fn map_unary(a: &Value, kind: &UnKind) -> Result<Value, String> {
    apply_elementwise(a, |v| match kind {
        UnKind::Neg => -v,
        UnKind::Pos => v,
        UnKind::Not => f64::from(v == 0.0),
    })
}

fn elementwise_where_bool(a: &Value, b: &Value, is_and: bool) -> Result<Value, String> {
    combine_elementwise(a, b, |x, y| {
        // Python's `and`/`or` return one of their operands, not a boolean.
        if is_and {
            if x != 0.0 { y } else { x }
        } else if x != 0.0 {
            x
        } else {
            y
        }
    })
}

fn elementwise_where(cond: &Value, yes: &Value, no: &Value) -> Result<Value, String> {
    if [cond, yes, no]
        .iter()
        .any(|value| matches!(value, Value::Columns(_)))
    {
        return where_columns(cond, yes, no);
    }
    // Coerce all operands to a common shape (scalar or vector).
    let n = cond.len_hint().or_else(|| yes.len_hint()).or(no.len_hint());
    let Some(n) = n else {
        let c = cond.scalar()?;
        let result = if c != 0.0 {
            yes.scalar()?
        } else {
            no.scalar()?
        };
        return Ok(Value::Scalar(result));
    };
    let to_vec = |value: &Value| -> Result<Vec<f64>, String> {
        match value {
            Value::Scalar(v) => Ok(vec![*v; n]),
            Value::Vector(v) if v.len() == n => Ok(v.clone()),
            Value::Vector(v) => Err(format!("shape mismatch: {} vs {}", v.len(), n)),
            Value::Columns(_) => Err("where does not support column matrices".to_string()),
        }
    };
    let c = to_vec(cond)?;
    let y = to_vec(yes)?;
    let z = to_vec(no)?;
    Ok(Value::Vector(
        (0..n)
            .map(|i| if c[i] != 0.0 { y[i] } else { z[i] })
            .collect(),
    ))
}

fn where_columns(cond: &Value, yes: &Value, no: &Value) -> Result<Value, String> {
    let mut shape: Option<(usize, usize)> = None;
    for value in [cond, yes, no] {
        match value {
            Value::Columns(cols) => {
                let rows = cols.first().map_or(0, Vec::len);
                if cols.iter().any(|col| col.len() != rows) {
                    return Err("where got ragged columns".to_string());
                }
                let current = (cols.len(), rows);
                if let Some(previous) = shape
                    && previous != current
                {
                    return Err(format!(
                        "shape mismatch: {}x{} vs {}x{}",
                        previous.0, previous.1, current.0, current.1
                    ));
                }
                shape = Some(current);
            }
            Value::Vector(_) => {
                return Err("where cannot broadcast a vector against a column matrix".to_string());
            }
            Value::Scalar(_) => {}
        }
    }
    let (ncols, rows) = shape.unwrap_or((0, 0));
    let at = |value: &Value, col: usize, row: usize| -> f64 {
        match value {
            Value::Scalar(v) => *v,
            Value::Columns(cols) => cols[col][row],
            Value::Vector(_) => unreachable!(),
        }
    };
    let mut out = vec![vec![0.0; rows]; ncols];
    for (col, column) in out.iter_mut().enumerate() {
        for (row, value) in column.iter_mut().enumerate() {
            *value = if at(cond, col, row) != 0.0 {
                at(yes, col, row)
            } else {
                at(no, col, row)
            };
        }
    }
    Ok(Value::Columns(out))
}

fn evaluate_call(name: &str, args: &[Value]) -> Result<Value, String> {
    let unary = |f: fn(f64) -> f64| -> Result<Value, String> {
        if args.len() != 1 {
            return Err(format!("'{name}' needs 1 argument"));
        }
        apply_elementwise(&args[0], f)
    };
    let binary = |f: fn(f64, f64) -> f64| -> Result<Value, String> {
        if args.len() != 2 {
            return Err(format!("'{name}' needs 2 arguments"));
        }
        combine_elementwise(&args[0], &args[1], f)
    };
    match name {
        "sin" => unary(f64::sin),
        "cos" => unary(f64::cos),
        "tan" => unary(f64::tan),
        "asin" | "arcsin" => unary(f64::asin),
        "acos" | "arccos" => unary(f64::acos),
        "atan" | "arctan" => unary(f64::atan),
        "sinh" => unary(f64::sinh),
        "cosh" => unary(f64::cosh),
        "tanh" => unary(f64::tanh),
        "exp" => unary(f64::exp),
        "log" | "ln" => unary(f64::ln),
        "log10" => unary(f64::log10),
        "sqrt" => unary(f64::sqrt),
        "abs" | "fabs" => unary(f64::abs),
        "floor" => unary(f64::floor),
        "ceil" => unary(f64::ceil),
        "square" => unary(|v| v * v),
        "sign" => unary(|v| {
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        }),
        "radians" | "deg2rad" => unary(|v| v.to_radians()),
        "degrees" | "rad2deg" => unary(|v| v.to_degrees()),
        "hypot" => binary(f64::hypot),
        "atan2" | "arctan2" => binary(f64::atan2),
        "power" => binary(|a, b| a.powf(b)),
        "minimum" => binary(minimum),
        "maximum" => binary(maximum),
        "clip" => {
            if args.len() != 3 {
                return Err("'clip' needs 3 arguments".to_string());
            }
            let a = &args[0];
            let low = &args[1];
            let high = &args[2];
            // Use where(where(a < low, low, a) > high, high, ...).
            let lower = elementwise_binary(a, low, &BinKind::Lt)?;
            let raised = elementwise_where(&lower, low, a)?;
            let upper = elementwise_binary(&raised, high, &BinKind::Gt)?;
            elementwise_where(&upper, high, &raised)
        }
        other => Err(format!("unknown function '{other}'")),
    }
}

#[derive(Clone, Copy, Debug)]
enum FastCall {
    Unary(fn(f64) -> f64),
    Binary(fn(f64, f64) -> f64),
    Hypot,
    Clip,
}

impl FastCall {
    fn from_name(name: &str) -> Option<Self> {
        let unary = |f: fn(f64) -> f64| Some(Self::Unary(f));
        let binary = |f: fn(f64, f64) -> f64| Some(Self::Binary(f));
        match name {
            "sin" => unary(f64::sin),
            "cos" => unary(f64::cos),
            "tan" => unary(f64::tan),
            "asin" | "arcsin" => unary(f64::asin),
            "acos" | "arccos" => unary(f64::acos),
            "atan" | "arctan" => unary(f64::atan),
            "sinh" => unary(f64::sinh),
            "cosh" => unary(f64::cosh),
            "tanh" => unary(f64::tanh),
            "exp" => unary(f64::exp),
            "log" | "ln" => unary(f64::ln),
            "log10" => unary(f64::log10),
            "sqrt" => unary(f64::sqrt),
            "abs" | "fabs" => unary(f64::abs),
            "floor" => unary(f64::floor),
            "ceil" => unary(f64::ceil),
            "square" => unary(|v| v * v),
            "sign" => unary(|v| {
                if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }),
            "radians" | "deg2rad" => unary(|v| v.to_radians()),
            "degrees" | "rad2deg" => unary(|v| v.to_degrees()),
            "hypot" => Some(Self::Hypot),
            "atan2" | "arctan2" => binary(f64::atan2),
            "power" => binary(|a, b| a.powf(b)),
            "minimum" => binary(minimum),
            "maximum" => binary(maximum),
            "clip" => Some(Self::Clip),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum FastExpr {
    Const(f64),
    Binding(usize),
    Var(usize),
    Column {
        source: Option<Box<FastExpr>>,
        slot: Option<usize>,
        index: usize,
    },
    Stack(Vec<FastExpr>),
    Bin {
        kind: BinKind,
        a: Box<FastExpr>,
        b: Box<FastExpr>,
    },
    Un {
        kind: UnKind,
        a: Box<FastExpr>,
    },
    Bool {
        and: bool,
        a: Box<FastExpr>,
        b: Box<FastExpr>,
    },
    Where {
        cond: Box<FastExpr>,
        yes: Box<FastExpr>,
        no: Box<FastExpr>,
    },
    Call {
        call: FastCall,
        args: Vec<FastExpr>,
    },
}

fn parse_bin_kind(kind: &str) -> Option<BinKind> {
    Some(match kind {
        "+" => BinKind::Add,
        "-" => BinKind::Sub,
        "*" => BinKind::Mul,
        "/" => BinKind::Div,
        "**" => BinKind::Pow,
        "%" => BinKind::Mod,
        "<" => BinKind::Lt,
        "<=" => BinKind::Le,
        ">" => BinKind::Gt,
        ">=" => BinKind::Ge,
        "==" => BinKind::Eq,
        "!=" => BinKind::Ne,
        _ => return None,
    })
}

fn compile_fast(expr: &Expr, names: &HashMap<String, usize>) -> Option<FastExpr> {
    match expr.op.as_str() {
        "const" => Some(FastExpr::Const(expr.value)),
        "var" => names.get(&expr.name).copied().map(FastExpr::Var),
        "binding" => Some(FastExpr::Binding(expr.index)),
        "column" => {
            if let Some(operand) = &expr.a {
                if operand.op == "var" {
                    let slot = names.get(&operand.name).copied()?;
                    Some(FastExpr::Column {
                        source: None,
                        slot: Some(slot),
                        index: expr.index,
                    })
                } else {
                    Some(FastExpr::Column {
                        source: Some(Box::new(compile_fast(operand, names)?)),
                        slot: None,
                        index: expr.index,
                    })
                }
            } else {
                let slot = names.get(&expr.name).copied()?;
                Some(FastExpr::Column {
                    source: None,
                    slot: Some(slot),
                    index: expr.index,
                })
            }
        }
        "stack" => {
            let mut args = Vec::with_capacity(expr.args.len());
            for arg in &expr.args {
                args.push(compile_fast(arg, names)?);
            }
            Some(FastExpr::Stack(args))
        }
        "bin" => Some(FastExpr::Bin {
            kind: parse_bin_kind(&expr.kind)?,
            a: Box::new(compile_fast(expr.a.as_deref()?, names)?),
            b: Box::new(compile_fast(expr.b.as_deref()?, names)?),
        }),
        "un" => Some(FastExpr::Un {
            kind: match expr.kind.as_str() {
                "-" => UnKind::Neg,
                "+" => UnKind::Pos,
                "not" => UnKind::Not,
                _ => return None,
            },
            a: Box::new(compile_fast(expr.a.as_deref()?, names)?),
        }),
        "bool" => Some(FastExpr::Bool {
            and: match expr.kind.as_str() {
                "and" => true,
                "or" => false,
                _ => return None,
            },
            a: Box::new(compile_fast(expr.a.as_deref()?, names)?),
            b: Box::new(compile_fast(expr.b.as_deref()?, names)?),
        }),
        "where" => Some(FastExpr::Where {
            cond: Box::new(compile_fast(expr.a.as_deref()?, names)?),
            yes: Box::new(compile_fast(expr.b.as_deref()?, names)?),
            no: Box::new(compile_fast(expr.c.as_deref()?, names)?),
        }),
        "call" => {
            let call = FastCall::from_name(&expr.name)?;
            let mut args = Vec::with_capacity(expr.args.len());
            for arg in &expr.args {
                args.push(compile_fast(arg, names)?);
            }
            Some(FastExpr::Call { call, args })
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
enum FlatOperand {
    Slot(usize),
    Const(f64),
    Binding(usize),
}

#[derive(Clone, Debug)]
enum FlatOp {
    Set {
        dest: usize,
        source: FlatOperand,
    },
    Column {
        dest: usize,
        source: FlatOperand,
        index: usize,
    },
    Stack {
        dest: usize,
        args: [FlatOperand; MAX_COLUMNS],
        len: usize,
    },
    Bin {
        dest: usize,
        kind: BinKind,
        a: FlatOperand,
        b: FlatOperand,
    },
    Un {
        dest: usize,
        kind: UnKind,
        a: FlatOperand,
    },
    Cube {
        dest: usize,
        a: FlatOperand,
    },
    Bool {
        dest: usize,
        and: bool,
        a: FlatOperand,
        b: FlatOperand,
    },
    Where {
        dest: usize,
        cond: FlatOperand,
        yes: FlatOperand,
        no: FlatOperand,
    },
    Call {
        dest: usize,
        call: FastCall,
        args: [FlatOperand; 3],
        len: usize,
    },
}

struct FastBuilder {
    ops: Vec<FlatOp>,
    next_slot: usize,
}

impl FastBuilder {
    fn temp(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        slot
    }

    fn dest(&mut self, target: Option<usize>) -> usize {
        target.unwrap_or_else(|| self.temp())
    }

    fn flatten(&mut self, expr: &FastExpr, target: Option<usize>) -> Option<FlatOperand> {
        match expr {
            FastExpr::Const(value) => {
                let source = FlatOperand::Const(*value);
                if let Some(dest) = target {
                    self.ops.push(FlatOp::Set { dest, source });
                    Some(FlatOperand::Slot(dest))
                } else {
                    Some(source)
                }
            }
            FastExpr::Binding(index) => {
                let source = FlatOperand::Binding(*index);
                if let Some(dest) = target {
                    self.ops.push(FlatOp::Set { dest, source });
                    Some(FlatOperand::Slot(dest))
                } else {
                    Some(source)
                }
            }
            FastExpr::Var(slot) => {
                let source = FlatOperand::Slot(*slot);
                if let Some(dest) = target {
                    self.ops.push(FlatOp::Set { dest, source });
                    Some(FlatOperand::Slot(dest))
                } else {
                    Some(source)
                }
            }
            FastExpr::Column {
                source,
                slot,
                index,
            } => {
                let source = match source {
                    Some(operand) => self.flatten(operand, None)?,
                    None => FlatOperand::Slot((*slot)?),
                };
                let dest = self.dest(target);
                self.ops.push(FlatOp::Column {
                    dest,
                    source,
                    index: *index,
                });
                Some(FlatOperand::Slot(dest))
            }
            FastExpr::Stack(args) => {
                if args.is_empty() || args.len() > MAX_COLUMNS {
                    return None;
                }
                let mut operands = [FlatOperand::Const(0.0); MAX_COLUMNS];
                for (i, arg) in args.iter().enumerate() {
                    operands[i] = self.flatten(arg, None)?;
                }
                let dest = self.dest(target);
                self.ops.push(FlatOp::Stack {
                    dest,
                    args: operands,
                    len: args.len(),
                });
                Some(FlatOperand::Slot(dest))
            }
            FastExpr::Bin { kind, a, b } => {
                if matches!(*kind, BinKind::Pow)
                    && matches!(b.as_ref(), FastExpr::Const(value) if *value == 3.0)
                {
                    let a = self.flatten(a, None)?;
                    let dest = self.dest(target);
                    self.ops.push(FlatOp::Cube { dest, a });
                    return Some(FlatOperand::Slot(dest));
                }
                let a = self.flatten(a, None)?;
                let b = self.flatten(b, None)?;
                let dest = self.dest(target);
                self.ops.push(FlatOp::Bin {
                    dest,
                    kind: *kind,
                    a,
                    b,
                });
                Some(FlatOperand::Slot(dest))
            }
            FastExpr::Un { kind, a } => {
                let a = self.flatten(a, None)?;
                let dest = self.dest(target);
                self.ops.push(FlatOp::Un {
                    dest,
                    kind: *kind,
                    a,
                });
                Some(FlatOperand::Slot(dest))
            }
            FastExpr::Bool { and, a, b } => {
                let a = self.flatten(a, None)?;
                let b = self.flatten(b, None)?;
                let dest = self.dest(target);
                self.ops.push(FlatOp::Bool {
                    dest,
                    and: *and,
                    a,
                    b,
                });
                Some(FlatOperand::Slot(dest))
            }
            FastExpr::Where { cond, yes, no } => {
                let cond = self.flatten(cond, None)?;
                let yes = self.flatten(yes, None)?;
                let no = self.flatten(no, None)?;
                let dest = self.dest(target);
                self.ops.push(FlatOp::Where {
                    dest,
                    cond,
                    yes,
                    no,
                });
                Some(FlatOperand::Slot(dest))
            }
            FastExpr::Call { call, args } => {
                if args.len() > 3 {
                    return None;
                }
                let mut operands = [FlatOperand::Const(0.0); 3];
                for (i, arg) in args.iter().enumerate() {
                    operands[i] = self.flatten(arg, None)?;
                }
                let dest = self.dest(target);
                self.ops.push(FlatOp::Call {
                    dest,
                    call: *call,
                    args: operands,
                    len: args.len(),
                });
                Some(FlatOperand::Slot(dest))
            }
        }
    }
}

#[derive(Clone, Debug)]
struct FlatProgram {
    ops: Vec<FlatOp>,
    result: FlatOperand,
    slots: usize,
}

#[derive(Clone, Debug)]
struct FastVectorField {
    flat: FlatProgram,
}

impl FastVectorField {
    fn compile(params: &[String], locals: &[(String, Expr)], result: &Expr) -> Option<Self> {
        if params.len() != 1 {
            return None;
        }
        let mut names: HashMap<String, usize> = HashMap::new();
        let mut slots = 0;
        for name in params {
            names.insert(name.clone(), slots);
            slots += 1;
        }
        let mut compiled = Vec::with_capacity(locals.len());
        for (name, expr) in locals {
            compiled.push(compile_fast(expr, &names)?);
            names.insert(name.clone(), slots);
            slots += 1;
        }
        let result = compile_fast(result, &names)?;
        let mut builder = FastBuilder {
            ops: Vec::new(),
            next_slot: 1 + compiled.len(),
        };
        for (i, expr) in compiled.iter().enumerate() {
            builder.flatten(expr, Some(1 + i))?;
        }
        let result = builder.flatten(&result, None)?;
        Some(Self {
            flat: FlatProgram {
                ops: builder.ops,
                result,
                slots: builder.next_slot,
            },
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum FastVal {
    Scalar(f64),
    Vector {
        off: usize,
        len: usize,
    },
    Columns {
        cols: [(usize, usize); MAX_COLUMNS],
        len: usize,
    },
}

impl FastVal {
    fn len(&self) -> Option<usize> {
        match self {
            FastVal::Scalar(_) => None,
            FastVal::Vector { len, .. } => Some(*len),
            FastVal::Columns { cols, len } => {
                if *len == 0 {
                    None
                } else {
                    Some(cols[0].1)
                }
            }
        }
    }

    fn at(&self, arena: &[f64], row: usize) -> f64 {
        match self {
            FastVal::Scalar(value) => *value,
            FastVal::Vector { off, .. } => arena[*off + row],
            FastVal::Columns { .. } => unreachable!("columns are not element-wise values"),
        }
    }
}

struct FastScratch {
    arena: Vec<f64>,
    values: Vec<FastVal>,
}

struct FastContext<'a> {
    arena: &'a mut Vec<f64>,
}

impl FastContext<'_> {
    fn push_vector(&mut self, len: usize, mut write: impl FnMut(&[f64], usize) -> f64) -> FastVal {
        let off = self.arena.len();
        self.arena.reserve(len);
        for row in 0..len {
            let value = write(self.arena, row);
            self.arena.push(value);
        }
        FastVal::Vector { off, len }
    }

    fn push_constant(&mut self, value: f64, len: usize) -> FastVal {
        let off = self.arena.len();
        self.arena.resize(off + len, value);
        FastVal::Vector { off, len }
    }

    fn push_unary<F: Fn(f64) -> f64>(&mut self, value: FastVal, op: F) -> Option<FastVal> {
        match value {
            FastVal::Scalar(v) => Some(FastVal::Scalar(op(v))),
            FastVal::Vector { off, len } => {
                let start = self.arena.len();
                self.arena.resize(start + len, 0.0);
                let (old, new) = self.arena.split_at_mut(start);
                let source = &old[off..off + len];
                for (dst, &v) in new.iter_mut().zip(source.iter()) {
                    *dst = op(v);
                }
                Some(FastVal::Vector { off: start, len })
            }
            FastVal::Columns { .. } => None,
        }
    }

    fn push_binary<F: Fn(f64, f64) -> f64>(
        &mut self,
        left: FastVal,
        right: FastVal,
        op: F,
    ) -> Option<FastVal> {
        match (left, right) {
            (FastVal::Scalar(x), FastVal::Scalar(y)) => Some(FastVal::Scalar(op(x, y))),
            (FastVal::Vector { off: a, len }, FastVal::Scalar(y)) => {
                let start = self.arena.len();
                self.arena.resize(start + len, 0.0);
                let (old, new) = self.arena.split_at_mut(start);
                let source = &old[a..a + len];
                for (dst, &x) in new.iter_mut().zip(source.iter()) {
                    *dst = op(x, y);
                }
                Some(FastVal::Vector { off: start, len })
            }
            (FastVal::Scalar(x), FastVal::Vector { off: b, len }) => {
                let start = self.arena.len();
                self.arena.resize(start + len, 0.0);
                let (old, new) = self.arena.split_at_mut(start);
                let source = &old[b..b + len];
                for (dst, &y) in new.iter_mut().zip(source.iter()) {
                    *dst = op(x, y);
                }
                Some(FastVal::Vector { off: start, len })
            }
            (
                FastVal::Vector {
                    off: a,
                    len: left_len,
                },
                FastVal::Vector {
                    off: b,
                    len: right_len,
                },
            ) if left_len == right_len => {
                let len = left_len;
                let start = self.arena.len();
                self.arena.resize(start + len, 0.0);
                let (old, new) = self.arena.split_at_mut(start);
                let left_slice = &old[a..a + len];
                let right_slice = &old[b..b + len];
                for ((dst, &x), &y) in new
                    .iter_mut()
                    .zip(left_slice.iter())
                    .zip(right_slice.iter())
                {
                    *dst = op(x, y);
                }
                Some(FastVal::Vector { off: start, len })
            }
            _ => None,
        }
    }

    fn push_bool(&mut self, left: FastVal, right: FastVal, and: bool) -> Option<FastVal> {
        // Python's `and`/`or` return one of their operands, not a boolean.
        self.push_binary(left, right, move |x, y| {
            if and {
                if x != 0.0 { y } else { x }
            } else if x != 0.0 {
                x
            } else {
                y
            }
        })
    }

    fn push_where(&mut self, cond: FastVal, yes: FastVal, no: FastVal) -> Option<FastVal> {
        if matches!(cond, FastVal::Columns { .. })
            || matches!(yes, FastVal::Columns { .. })
            || matches!(no, FastVal::Columns { .. })
        {
            return None;
        }
        let Some(len) = Self::vector_len(&[&cond, &yes, &no]) else {
            return match (cond, yes, no) {
                (FastVal::Scalar(c), FastVal::Scalar(y), FastVal::Scalar(z)) => {
                    Some(FastVal::Scalar(if c != 0.0 { y } else { z }))
                }
                _ => None,
            };
        };
        Some(self.push_vector(len, |arena, row| {
            if cond.at(arena, row) != 0.0 {
                yes.at(arena, row)
            } else {
                no.at(arena, row)
            }
        }))
    }

    fn push_clip(&mut self, a: FastVal, low: FastVal, high: FastVal) -> Option<FastVal> {
        if matches!(a, FastVal::Columns { .. })
            || matches!(low, FastVal::Columns { .. })
            || matches!(high, FastVal::Columns { .. })
        {
            return None;
        }
        let clip = |a: f64, low: f64, high: f64| {
            let raised = if a < low { low } else { a };
            if raised > high { high } else { raised }
        };
        let Some(len) = Self::vector_len(&[&a, &low, &high]) else {
            return match (a, low, high) {
                (FastVal::Scalar(a), FastVal::Scalar(low), FastVal::Scalar(high)) => {
                    Some(FastVal::Scalar(clip(a, low, high)))
                }
                _ => None,
            };
        };
        Some(self.push_vector(len, |arena, row| {
            clip(a.at(arena, row), low.at(arena, row), high.at(arena, row))
        }))
    }

    fn eval_flat(
        &mut self,
        fast: &FlatProgram,
        slots: &mut [FastVal],
        bindings: &[f64],
    ) -> Option<()> {
        for op in &fast.ops {
            match op {
                FlatOp::Set { dest, source } => {
                    slots[*dest] = operand_value(*source, slots, bindings)?;
                }
                FlatOp::Column {
                    dest,
                    source,
                    index,
                } => {
                    let value = operand_value(*source, slots, bindings)?;
                    match value {
                        FastVal::Columns { cols, len } if *index < len => {
                            let (off, len) = cols[*index];
                            slots[*dest] = FastVal::Vector { off, len };
                        }
                        _ => return None,
                    }
                }
                FlatOp::Stack { dest, args, len } => {
                    let mut items = [FastVal::Scalar(0.0); MAX_COLUMNS];
                    for i in 0..*len {
                        items[i] = operand_value(args[i], slots, bindings)?;
                    }
                    let mut expected: Option<usize> = None;
                    for item in &items[..*len] {
                        match item {
                            FastVal::Vector { len, .. } => {
                                if let Some(previous) = expected {
                                    if previous == 0 || previous != *len {
                                        return None;
                                    }
                                } else {
                                    expected = Some(*len);
                                }
                            }
                            FastVal::Scalar(_) => {
                                if expected.is_none() {
                                    expected = Some(0);
                                }
                            }
                            FastVal::Columns { .. } => return None,
                        }
                    }
                    let col_len = expected?;
                    if col_len == 0 {
                        return None;
                    }
                    let mut cols = [(0usize, 0usize); MAX_COLUMNS];
                    for (i, item) in items[..*len].iter().enumerate() {
                        match *item {
                            FastVal::Vector { off, len: n } => cols[i] = (off, n),
                            FastVal::Scalar(value) => {
                                let column = self.push_constant(value, col_len);
                                if let FastVal::Vector { off, len: n } = column {
                                    cols[i] = (off, n);
                                }
                            }
                            FastVal::Columns { .. } => return None,
                        }
                    }
                    slots[*dest] = FastVal::Columns { cols, len: *len };
                }
                FlatOp::Bin { dest, kind, a, b } => {
                    let left = operand_value(*a, slots, bindings)?;
                    let right = operand_value(*b, slots, bindings)?;
                    let value = match *kind {
                        BinKind::Add => self.push_binary(left, right, |x, y| x + y),
                        BinKind::Sub => self.push_binary(left, right, |x, y| x - y),
                        BinKind::Mul => self.push_binary(left, right, |x, y| x * y),
                        BinKind::Div => self.push_binary(left, right, |x, y| x / y),
                        BinKind::Pow => self.push_binary(left, right, |x, y| x.powf(y)),
                        BinKind::Mod => self.push_binary(left, right, floored_mod),
                        BinKind::Lt => self.push_binary(left, right, |x, y| f64::from(x < y)),
                        BinKind::Le => self.push_binary(left, right, |x, y| f64::from(x <= y)),
                        BinKind::Gt => self.push_binary(left, right, |x, y| f64::from(x > y)),
                        BinKind::Ge => self.push_binary(left, right, |x, y| f64::from(x >= y)),
                        BinKind::Eq => self.push_binary(left, right, |x, y| f64::from(x == y)),
                        BinKind::Ne => self.push_binary(left, right, |x, y| f64::from(x != y)),
                    }?;
                    slots[*dest] = value;
                }
                FlatOp::Un { dest, kind, a } => {
                    let value = operand_value(*a, slots, bindings)?;
                    let result = match *kind {
                        UnKind::Neg => self.push_unary(value, |v| -v),
                        UnKind::Pos => self.push_unary(value, |v| v),
                        UnKind::Not => self.push_unary(value, |v| f64::from(v == 0.0)),
                    }?;
                    slots[*dest] = result;
                }
                FlatOp::Cube { dest, a } => {
                    let value = operand_value(*a, slots, bindings)?;
                    slots[*dest] = self.push_unary(value, |v| v * v * v)?;
                }
                FlatOp::Bool { dest, and, a, b } => {
                    let left = operand_value(*a, slots, bindings)?;
                    let right = operand_value(*b, slots, bindings)?;
                    slots[*dest] = self.push_bool(left, right, *and)?;
                }
                FlatOp::Where {
                    dest,
                    cond,
                    yes,
                    no,
                } => {
                    let cond = operand_value(*cond, slots, bindings)?;
                    let yes = operand_value(*yes, slots, bindings)?;
                    let no = operand_value(*no, slots, bindings)?;
                    slots[*dest] = self.push_where(cond, yes, no)?;
                }
                FlatOp::Call {
                    dest,
                    call,
                    args,
                    len,
                } => {
                    let mut values = [FastVal::Scalar(0.0); 3];
                    for i in 0..*len {
                        values[i] = operand_value(args[i], slots, bindings)?;
                    }
                    let result = match call {
                        FastCall::Unary(f) => {
                            if *len != 1 {
                                return None;
                            }
                            self.push_unary(values[0], *f)?
                        }
                        FastCall::Binary(f) => {
                            if *len != 2 {
                                return None;
                            }
                            self.push_binary(values[0], values[1], *f)?
                        }
                        FastCall::Hypot => {
                            if *len != 2 {
                                return None;
                            }
                            self.push_binary(values[0], values[1], fast_hypot)?
                        }
                        FastCall::Clip => {
                            if *len != 3 {
                                return None;
                            }
                            self.push_clip(values[0], values[1], values[2])?
                        }
                    };
                    slots[*dest] = result;
                }
            }
        }
        Some(())
    }

    fn vector_len(values: &[&FastVal]) -> Option<usize> {
        let mut len: Option<usize> = None;
        for value in values {
            if let Some(n) = value.len() {
                if let Some(previous) = len {
                    if previous != n {
                        return None;
                    }
                } else {
                    len = Some(n);
                }
            }
        }
        len
    }
}

fn fast_hypot(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();
    if ax > 1e150 || ay > 1e150 || (ax < 1e-150 && ay < 1e-150) {
        x.hypot(y)
    } else {
        (x * x + y * y).sqrt()
    }
}

fn operand_value(operand: FlatOperand, values: &[FastVal], bindings: &[f64]) -> Option<FastVal> {
    match operand {
        FlatOperand::Slot(slot) => values.get(slot).copied(),
        FlatOperand::Const(value) => Some(FastVal::Scalar(value)),
        FlatOperand::Binding(index) => bindings.get(index).copied().map(FastVal::Scalar),
    }
}

/// A compiled expression program in JSON IR form.
#[derive(Clone, Debug)]
pub struct ExprProgram {
    params: Vec<String>,
    locals: Vec<(String, Expr)>,
    result: Expr,
    binding_count: usize,
    fast: Option<FastVectorField>,
}

impl ExprProgram {
    /// Parse a program from the JSON IR produced by the Python lowerer.
    pub fn from_json(source: &str) -> Result<Self, String> {
        let json: Json = serde_json::from_str(source).map_err(|e| format!("bad IR JSON: {e}"))?;
        let obj = json.as_object().ok_or("program must be a JSON object")?;
        let params = obj
            .get("params")
            .and_then(Json::as_array)
            .ok_or("program needs 'params' array")?
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "parameter names must be strings".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let binding_count = obj.get("binding_count").and_then(Json::as_u64).unwrap_or(0) as usize;
        let mut locals = Vec::new();
        if let Some(items) = obj.get("locals").and_then(Json::as_array) {
            for item in items {
                let item_obj = item.as_object().ok_or("local must be an object")?;
                let name = item_obj
                    .get("name")
                    .and_then(Json::as_str)
                    .ok_or("local needs a name")?
                    .to_string();
                let expr_json = item_obj.get("expr").ok_or("local needs an expr")?;
                locals.push((name, Expr::parse(expr_json)?));
            }
        }
        let result = Expr::parse(obj.get("result").ok_or("program needs 'result'")?)?;
        let fast = FastVectorField::compile(&params, &locals, &result);
        Ok(Self {
            params,
            locals,
            result,
            binding_count,
            fast,
        })
    }

    /// Parameter names in function-signature order.
    pub fn params(&self) -> &[String] {
        &self.params
    }

    /// Number of dynamic binding values the program references.
    pub fn binding_count(&self) -> usize {
        self.binding_count
    }

    /// Evaluate with already-prepared parameter values.
    pub fn eval(&self, inputs: &[Value], bindings: &[f64]) -> Result<Value, String> {
        if inputs.len() != self.params.len() {
            return Err(format!(
                "expected {} inputs, got {}",
                self.params.len(),
                inputs.len()
            ));
        }
        let mut env: Vec<(String, Value)> = self
            .params
            .iter()
            .cloned()
            .zip(inputs.iter().cloned())
            .collect();
        for (name, expr) in &self.locals {
            let value = expr.eval(&env, bindings)?;
            env.push((name.clone(), value));
        }
        self.result.eval(&env, bindings)
    }

    /// Evaluate a vector field `(N, dim) -> (N, dim)` through the first parameter.
    pub fn eval_vector_field(
        &self,
        coords: &[f64],
        dim: usize,
        bindings: &[f64],
    ) -> Result<Vec<f64>, String> {
        let mut out = Vec::new();
        self.eval_vector_field_into(coords, dim, bindings, &mut out)?;
        Ok(out)
    }

    /// Evaluate a vector field into a reusable flat output buffer.
    pub fn eval_vector_field_into(
        &self,
        coords: &[f64],
        dim: usize,
        bindings: &[f64],
        out: &mut Vec<f64>,
    ) -> Result<(), String> {
        if self.params.len() != 1 {
            return Err(format!(
                "vector field program needs 1 parameter, has {}",
                self.params.len()
            ));
        }
        if dim == 0 || !coords.len().is_multiple_of(dim) {
            return Err(format!(
                "coordinate buffer length {} is not divisible by dimension {dim}",
                coords.len()
            ));
        }
        let rows = coords.len() / dim;
        out.clear();
        if let Some(fast) = &self.fast
            && self
                .eval_fast_vector_field(fast, coords, dim, rows, bindings, out)
                .is_some()
        {
            return Ok(());
        }
        out.clear();
        let mut columns = vec![Vec::with_capacity(rows); dim];
        for row in 0..rows {
            for col in 0..dim {
                columns[col].push(coords[row * dim + col]);
            }
        }
        let result = self.eval(&[Value::Columns(columns)], bindings)?;
        match result {
            Value::Columns(cols) => {
                if cols.len() != dim {
                    return Err(format!(
                        "field returned width {}, expected {dim}",
                        cols.len()
                    ));
                }
                if cols.iter().any(|col| col.len() != rows) {
                    return Err("field returned ragged columns".to_string());
                }
                out.reserve(coords.len());
                for row in 0..rows {
                    for col in &cols {
                        out.push(col[row]);
                    }
                }
                Ok(())
            }
            other => Err(format!(
                "vector field must return stacked columns, got {other:?}"
            )),
        }
    }

    fn eval_fast_vector_field(
        &self,
        fast: &FastVectorField,
        coords: &[f64],
        dim: usize,
        rows: usize,
        bindings: &[f64],
        out: &mut Vec<f64>,
    ) -> Option<()> {
        if dim > MAX_COLUMNS {
            return None;
        }
        FAST_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let FastScratch { arena, values, .. } = &mut *scratch;
            arena.clear();
            arena.reserve(rows * (dim + fast.flat.ops.len() * 2 + 4));
            let mut columns = [(0usize, 0usize); MAX_COLUMNS];
            for col in 0..dim {
                let off = arena.len();
                for row in 0..rows {
                    arena.push(coords[row * dim + col]);
                }
                columns[col] = (off, rows);
            }
            values.clear();
            values.resize(fast.flat.slots, FastVal::Scalar(0.0));
            values[0] = FastVal::Columns {
                cols: columns,
                len: dim,
            };
            let mut context = FastContext { arena };
            context.eval_flat(&fast.flat, values, bindings)?;
            let result = operand_value(fast.flat.result, values, bindings)?;
            let FastVal::Columns { cols, len } = result else {
                return None;
            };
            if len != dim {
                return None;
            }
            for &(_, col_len) in &cols[..len] {
                if col_len != rows {
                    return None;
                }
            }
            out.clear();
            out.reserve(coords.len());
            for row in 0..rows {
                for &(off, _) in &cols[..len] {
                    out.push(context.arena[off + row]);
                }
            }
            Some(())
        })
    }

    /// Sample a scalar grid program `func(x, y, z)` on a Cartesian grid.
    ///
    /// Grid points are ordered with z fastest, then y, then x, matching
    /// `numpy.meshgrid(..., indexing="ij")` flattened in C order. Large grids
    /// are split into contiguous chunks across CPU threads; every chunk writes
    /// to a fixed output position, so results stay deterministic.
    pub fn eval_grid(
        &self,
        xs: &[f64],
        ys: &[f64],
        zs: &[f64],
        bindings: &[f64],
    ) -> Result<Vec<f64>, String> {
        if self.params.len() != 3 {
            return Err(format!(
                "grid program needs 3 parameters, has {}",
                self.params.len()
            ));
        }
        let nx = xs.len();
        let ny = ys.len();
        let nz = zs.len();
        let rows = nx * ny * nz;
        if rows < 8192 {
            return self.eval_grid_range(xs, ys, zs, bindings, 0, rows);
        }
        let available = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let threads = available.min(rows.div_ceil(4096)).max(1);
        if threads <= 1 {
            return self.eval_grid_range(xs, ys, zs, bindings, 0, rows);
        }
        let chunk = rows.div_ceil(threads);
        let mut results: Vec<Result<Vec<f64>, String>> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut start = 0;
            while start < rows {
                let end = (start + chunk).min(rows);
                handles.push(
                    scope.spawn(move || self.eval_grid_range(xs, ys, zs, bindings, start, end)),
                );
                start = end;
            }
            for handle in handles {
                results.push(
                    handle.join().unwrap_or_else(|_| {
                        Err("grid evaluation worker thread panicked".to_string())
                    }),
                );
            }
        });
        let mut output = Vec::with_capacity(rows);
        for result in results {
            output.extend(result?);
        }
        Ok(output)
    }

    fn eval_grid_range(
        &self,
        xs: &[f64],
        ys: &[f64],
        zs: &[f64],
        bindings: &[f64],
        start: usize,
        end: usize,
    ) -> Result<Vec<f64>, String> {
        let ny = ys.len();
        let nz = zs.len();
        let count = end - start;
        let mut x = Vec::with_capacity(count);
        let mut y = Vec::with_capacity(count);
        let mut z = Vec::with_capacity(count);
        for row in start..end {
            let iz = row % nz;
            let tmp = row / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;
            x.push(xs[ix]);
            y.push(ys[iy]);
            z.push(zs[iz]);
        }
        let result = self.eval(
            &[Value::Vector(x), Value::Vector(y), Value::Vector(z)],
            bindings,
        )?;
        match result {
            Value::Scalar(v) => Ok(vec![v; count]),
            Value::Vector(values) => {
                if values.len() == count {
                    Ok(values)
                } else if values.len() == 1 {
                    Ok(vec![values[0]; count])
                } else {
                    Err(format!(
                        "grid field returned {} values, expected {count}",
                        values.len()
                    ))
                }
            }
            Value::Columns(_) => Err("grid field must return a scalar array".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(json: &str) -> ExprProgram {
        ExprProgram::from_json(json).expect("program parses")
    }

    #[test]
    fn evaluates_vector_field() {
        let json = r#"{
            "params": ["coords"],
            "binding_count": 1,
            "locals": [
                {"name": "x", "expr": {"op": "column", "name": "coords", "index": 0}},
                {"name": "y", "expr": {"op": "column", "name": "coords", "index": 1}},
                {"name": "off", "expr": {"op": "binding", "index": 0}}
            ],
            "result": {
                "op": "stack",
                "args": [
                    {"op": "bin", "kind": "*", "a": {"op": "var", "name": "y"}, "b": {"op": "var", "name": "off"}},
                    {"op": "un", "kind": "-", "a": {"op": "var", "name": "x"}}
                ]
            }
        }"#;
        let prog = program(json);
        let out = prog
            .eval_vector_field(&[1.0, 2.0, 3.0, 4.0], 2, &[2.0])
            .unwrap();
        assert_eq!(out, vec![4.0, -1.0, 8.0, -3.0]);
    }

    #[test]
    fn evaluates_column_matrix_arithmetic() {
        let json = r#"{
            "params": ["coords"],
            "locals": [],
            "result": {"op": "bin", "kind": "*", "a": {"op": "var", "name": "coords"}, "b": {"op": "const", "v": 2.0}}
        }"#;
        let prog = program(json);
        let out = prog
            .eval_vector_field(&[1.0, 2.0, 3.0, 4.0], 2, &[])
            .unwrap();
        assert_eq!(out, vec![2.0, 4.0, 6.0, 8.0]);

        let json = r#"{
            "params": ["coords"],
            "locals": [],
            "result": {"op": "bin", "kind": "+", "a": {"op": "const", "v": 1.0}, "b": {"op": "var", "name": "coords"}}
        }"#;
        let prog = program(json);
        let out = prog
            .eval_vector_field(&[1.0, 2.0, 3.0, 4.0], 2, &[])
            .unwrap();
        assert_eq!(out, vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn evaluates_column_matrix_where_and_unary() {
        // where(coords > 0, -coords, 0)
        let json = r#"{
            "params": ["coords"],
            "locals": [],
            "result": {
                "op": "where",
                "a": {"op": "bin", "kind": ">", "a": {"op": "var", "name": "coords"}, "b": {"op": "const", "v": 0.0}},
                "b": {"op": "un", "kind": "-", "a": {"op": "var", "name": "coords"}},
                "c": {"op": "const", "v": 0.0}
            }
        }"#;
        let prog = program(json);
        let out = prog
            .eval_vector_field(&[1.0, -2.0, 3.0, -4.0], 2, &[])
            .unwrap();
        assert_eq!(out, vec![-1.0, 0.0, -3.0, 0.0]);
    }

    #[test]
    fn evaluates_column_matrix_calls() {
        // abs(coords)
        let json = r#"{
            "params": ["coords"],
            "locals": [],
            "result": {"op": "call", "name": "abs", "args": [{"op": "var", "name": "coords"}]}
        }"#;
        let prog = program(json);
        let out = prog
            .eval_vector_field(&[-1.0, 2.0, -3.0, 4.0], 2, &[])
            .unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn evaluates_grid_program() {
        let json = r#"{
            "params": ["x", "y", "z"],
            "binding_count": 0,
            "locals": [],
            "result": {
                "op": "bin", "kind": "+",
                "a": {"op": "bin", "kind": "+",
                      "a": {"op": "bin", "kind": "*", "a": {"op": "var", "name": "x"}, "b": {"op": "var", "name": "x"}},
                      "b": {"op": "bin", "kind": "*", "a": {"op": "var", "name": "y"}, "b": {"op": "var", "name": "y"}}},
                "b": {"op": "bin", "kind": "*", "a": {"op": "var", "name": "z"}, "b": {"op": "var", "name": "z"}}
            }
        }"#;
        let prog = program(json);
        let out = prog
            .eval_grid(&[0.0, 1.0], &[0.0, 2.0], &[0.0, 3.0], &[])
            .unwrap();
        assert_eq!(out, vec![0.0, 9.0, 4.0, 13.0, 1.0, 10.0, 5.0, 14.0]);
    }

    #[test]
    fn follows_python_modulo_boolean_and_minmax_semantics() {
        assert_eq!(floored_mod(-1.0, 3.0), 2.0);
        assert_eq!(floored_mod(1.0, -3.0), -2.0);
        assert_eq!(floored_mod(-1.0, -3.0), -1.0);
        assert_eq!(floored_mod(7.5, 2.5), 0.0);

        assert_eq!(minimum(1.0, 2.0), 1.0);
        assert!(minimum(1.0, f64::NAN).is_nan());
        assert!(maximum(f64::NAN, 1.0).is_nan());

        // and/or return an operand rather than a boolean
        let two = Value::Scalar(2.0);
        let five = Value::Scalar(5.0);
        let zero = Value::Scalar(0.0);
        assert_eq!(
            elementwise_where_bool(&two, &five, true).unwrap(),
            Value::Scalar(5.0)
        );
        assert_eq!(
            elementwise_where_bool(&zero, &five, true).unwrap(),
            Value::Scalar(0.0)
        );
        assert_eq!(
            elementwise_where_bool(&two, &five, false).unwrap(),
            Value::Scalar(2.0)
        );
        assert_eq!(
            elementwise_where_bool(&zero, &five, false).unwrap(),
            Value::Scalar(5.0)
        );
    }

    #[test]
    fn rejects_malformed_ir() {
        assert!(ExprProgram::from_json("{}").is_err());
        assert!(ExprProgram::from_json("not json").is_err());
        let prog = program(r#"{"params":["x"],"locals":[],"result":{"op":"missing"}}"#);
        assert!(prog.eval(&[Value::Scalar(1.0)], &[]).is_err());
    }
}
