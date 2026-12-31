//! Does nothing. Useful to time a replay and to check what a period contains.

use crate::sim::strategy::{Ctx, Event, Strategy};

pub struct Noop;

impl Strategy for Noop {
    fn on_event(&mut self, _event: &Event, _ctx: &mut Ctx) {}
}
