//! Which table views a shader stores through (LiveVI, local, 2026-11-26;
//! `VICTORY_UAV_WRITTEN=1`, [`crate::pipeline::Translated::written`]).
//!
//! A shader that stores to any buffer had every unordered-access view of
//! its tables declared written: their whole ranges (the title's 174, 90 and
//! 50 MB buffers among them) were waited for and copied back after each
//! list. This traces each buffer store and atomic to the table entry its
//! descriptor is loaded from, with the translator's own resource tracker,
//! so a view no store names counts as only read.
//!
//! Kept out of `victory-shader` on purpose: any change to that crate's
//! source re-keys the translated-shader cache, and every shader would be
//! translated again.

use victory_shader::gfx10::Encoding;
use victory_shader::ir::Program;
use victory_shader::resource::{Resources, Role, Source, track};
use victory_shader::{NativeProgram, ResourceType, RootParam, RootType, UsedResource};

/// By entry of `native.used`: whether the program may store through that
/// view. `None` when that is not known for every store (code that does not
/// decode or trace, a jump to a computed address, stores by address,
/// descriptors not loaded from a table): then every view counts as written.
pub(crate) fn written(native: &NativeProgram) -> Option<Vec<bool>> {
    let p = victory_shader::spill::build(native).ok()?;
    let st = victory_shader::structure::structure(&p).ok();
    let res = track(&p, &native.layout, native.stage, st.as_ref()).ok()?;
    written_in(&p, &res, &native.layout, &native.used)
}

/// [`written`] for a traced program.
pub(crate) fn written_in(
    p: &Program,
    res: &Resources,
    layout: &[RootParam],
    used: &[UsedResource],
) -> Option<Vec<bool>> {
    let mut out = vec![false; used.len()];
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let m = &inst.machine;
            let memory = matches!(
                m.encoding,
                Encoding::Mubuf | Encoding::Mtbuf | Encoding::Smem | Encoding::Flat | Encoding::Global
            );
            let Some(name) = m.name() else {
                if memory || m.encoding == Encoding::Sop1 {
                    return None;
                }
                continue;
            };
            if matches!(name, "s_setpc_b64" | "s_swappc_b64") {
                return None;
            }
            if !memory || !(name.contains("store") || name.contains("atomic")) || name.contains("scratch") {
                continue;
            }
            // Stores by address (and scalar stores not by descriptor) may
            // reach any buffer's memory.
            let by_descriptor =
                matches!(m.encoding, Encoding::Mubuf | Encoding::Mtbuf) || name.starts_with("s_buffer_");
            if !by_descriptor {
                return None;
            }
            let mut any = false;
            for d in res.descriptors.iter().filter(|d| d.site == (b, i) && d.role == Role::Resource) {
                any = true;
                for leaf in d.source.leaves() {
                    let Source::Loaded { load, first } = leaf else {
                        return None;
                    };
                    let a = res.scalar.iter().find(|s| s.0 == *load)?.1;
                    let param = layout.get(a.param)?;
                    if param.root != RootType::Table {
                        return None;
                    }
                    let in_slot = |u: &UsedResource| {
                        u.root == RootType::Table && u.slot == param.slot && u.kind == ResourceType::Uav
                    };
                    let mut hit = false;
                    if a.dynamic.is_none() && a.offset % 4 == 0 {
                        let d = a.offset / 4 + u32::from(*first);
                        for (k, u) in used.iter().enumerate() {
                            if in_slot(u)
                                && (u.table_offset_dwords == d
                                    || u.table_offset_dwords == d + param.table_offset_dwords)
                            {
                                out[k] = true;
                                hit = true;
                            }
                        }
                    }
                    if !hit {
                        // An index the code computes, or a place no view
                        // names: every view of the table may be the one.
                        for (k, u) in used.iter().enumerate() {
                            if in_slot(u) {
                                out[k] = true;
                                hit = true;
                            }
                        }
                    }
                    if !hit {
                        return None;
                    }
                }
            }
            if !any {
                return None;
            }
        }
    }
    Some(out)
}

/// By entry of `native.used`: whether the translation reaches that buffer
/// view only as raw bytes (LiveVI, local, 2026-11-26; `VICTORY_RAW_VIEWS=0`
/// off). The translator turns every buffer access that is not a `_format_`
/// one (dword loads and stores, atomics, byte and short accesses, scalar
/// buffer loads) into a raw access at index times the entry's stride, and
/// leaves `_format_` ones typed. A raw access through a typed view is
/// undefined on the host: the scene histogram (`214cae4f6e1ef745`) adds
/// into typed R32_UINT views and on the RX 9070 XT only its first bin kept
/// anything, so the average luminance came out 0, the exposure went to its
/// maximum and outdoor play was white (runs 180546 to 190125). An entry also
/// reached by a `_format_` access, or by an index the code computes, is left
/// as it is (`false`).
pub(crate) fn raw_read(native: &NativeProgram) -> Option<Vec<bool>> {
    let p = victory_shader::spill::build(native).ok()?;
    let st = victory_shader::structure::structure(&p).ok();
    let res = track(&p, &native.layout, native.stage, st.as_ref()).ok()?;
    Some(raw_read_in(&p, &res, &native.layout, &native.used))
}

/// [`raw_read`] for a traced program.
pub(crate) fn raw_read_in(p: &Program, res: &Resources, layout: &[RootParam], used: &[UsedResource]) -> Vec<bool> {
    let mut raw = vec![false; used.len()];
    let mut typed = vec![false; used.len()];
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let m = &inst.machine;
            let Some(name) = m.name() else {
                continue;
            };
            let buffer = matches!(m.encoding, Encoding::Mubuf | Encoding::Mtbuf);
            let scalar = m.encoding == Encoding::Smem && name.starts_with("s_buffer_load");
            if !(buffer || scalar) || name.ends_with("_inv") {
                continue;
            }
            let is_typed = buffer && (m.encoding == Encoding::Mtbuf || name.contains("_format_"));
            for d in res.descriptors.iter().filter(|d| d.site == (b, i) && d.role == Role::Resource) {
                for leaf in d.source.leaves() {
                    let Source::Loaded { load, first } = leaf else {
                        continue;
                    };
                    let Some(a) = res.scalar.iter().find(|s| s.0 == *load).map(|s| s.1) else {
                        continue;
                    };
                    let Some(param) = layout.get(a.param) else {
                        continue;
                    };
                    if param.root != RootType::Table || a.dynamic.is_some() || a.offset % 4 != 0 {
                        continue;
                    }
                    let at = a.offset / 4 + u32::from(*first);
                    for (k, u) in used.iter().enumerate() {
                        if u.root == RootType::Table
                            && u.slot == param.slot
                            && u.kind != ResourceType::Cbv
                            && (u.table_offset_dwords == at || u.table_offset_dwords == at + param.table_offset_dwords)
                        {
                            if is_typed {
                                typed[k] = true;
                            } else {
                                raw[k] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    raw.iter().zip(&typed).map(|(&r, &t)| r && !t).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::HwStage;
    use victory_shader::ResourceType::{Srv, Uav};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// A load from the table's view at dword 0 and a store through the one
    /// at dword 16: only the second counts as written.
    const READ_ONE_WRITE_OTHER: &[u32] = &[
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000,
        0x8003_0C10, // buffer_load_dword v12, v16, s[12:15], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];

    fn view(kind: ResourceType, table_offset_dwords: u32) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }
    }

    fn written_words(words: &[u32], used: &[UsedResource]) -> Option<Vec<bool>> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = victory_shader::ir::build(&code, false, 256).unwrap();
        let layout = [RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let st = victory_shader::structure::structure(&p).ok();
        let res = track(&p, &layout, HwStage::Cs, st.as_ref()).unwrap();
        written_in(&p, &res, &layout, used)
    }

    #[test]
    fn only_views_a_store_names_are_written() {
        let used = [view(Uav, 0), view(Uav, 16), view(Srv, 8)];
        assert_eq!(written_words(READ_ONE_WRITE_OTHER, &used), Some(vec![false, true, false]));
    }

    #[test]
    fn a_store_through_no_named_view_writes_every_view_of_its_table() {
        let used = [view(Uav, 0), view(Uav, 24), view(Srv, 16)];
        assert_eq!(written_words(READ_ONE_WRITE_OTHER, &used), Some(vec![true, true, false]));
    }

    #[test]
    fn dword_accesses_are_raw_reads_of_their_views() {
        let code: Vec<u8> = READ_ONE_WRITE_OTHER.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = victory_shader::ir::build(&code, false, 256).unwrap();
        let layout = [RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let st = victory_shader::structure::structure(&p).ok();
        let res = track(&p, &layout, HwStage::Cs, st.as_ref()).unwrap();
        let used = [view(Srv, 0), view(Uav, 16), view(Srv, 8)];
        assert_eq!(raw_read_in(&p, &res, &layout, &used), vec![true, true, false]);
    }

    #[test]
    fn code_without_stores_writes_nothing() {
        let mut words = READ_ONE_WRITE_OTHER.to_vec();
        // Drop the store (its two dwords before s_endpgm).
        words.drain(words.len() - 3..words.len() - 1);
        assert_eq!(written_words(&words, &[view(Uav, 0), view(Uav, 16)]), Some(vec![false, false]));
    }
}
