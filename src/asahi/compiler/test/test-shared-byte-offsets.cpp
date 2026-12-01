/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
}

static void
check_offset(unsigned bits, unsigned add, int base, uint32_t mask,
             bool store, bool expected)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared-byte-offset");
   nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   v = nir_iand_imm(&b, v, mask);
   nir_def *sum = nir_iadd_imm(&b, v, add);
   nir_def *index = nir_u2u16(&b, nir_ushr_imm(&b, sum, util_logbase2(bits / 8)));
   nir_intrinsic_instr *intr;
   if (store) {
      intr = nir_store_shared(&b, nir_imm_intN_t(&b, 0, bits), index,
                              .base = base, .align_mul = bits / 8);
   } else {
      nir_def *value = nir_load_shared(&b, 1, bits, index, .base = base,
                                        .align_mul = bits / 8);
      intr = nir_def_as_intrinsic(value);
   }
   EXPECT_EQ(agx_nir_opt_shared_byte_offsets(b.shader), expected);
   EXPECT_EQ(nir_intrinsic_base(intr), base + (expected ? add : 0));
   EXPECT_EQ(nir_get_io_offset_src(intr)->ssa == index, !expected);
   nir_validate_shader(b.shader, "shared-byte-offset result");
   ralloc_free(b.shader);
}

TEST(SharedByteOffsets, Load32) { check_offset(32, 12, 0, 4095, false, true); }
TEST(SharedByteOffsets, Store32) { check_offset(32, 56, 0, 4095, true, true); }
TEST(SharedByteOffsets, Load16) { check_offset(16, 14, 0, 4095, false, true); }
TEST(SharedByteOffsets, ExistingBase) { check_offset(32, 12, 16, 4095, false, true); }
TEST(SharedByteOffsets, ByteOffsetTooLarge) { check_offset(32, 256, 0, 4095, false, false); }
TEST(SharedByteOffsets, BaseOverflow) { check_offset(32, 16, 240, 4095, false, false); }
TEST(SharedByteOffsets, Misaligned) { check_offset(32, 3, 0, 4095, false, false); }
TEST(SharedByteOffsets, AdditionWrap) { check_offset(32, 12, 0, UINT32_MAX, false, false); }
TEST(SharedByteOffsets, NarrowingWrap) { check_offset(32, 12, 0, 262143, false, false); }
TEST(SharedByteOffsets, ExactBoundary) { check_offset(32, 12, 0, 262131, false, true); }

static nir_builder
workgroup_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static unsigned
count_alu(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
         }
      }
   }
   return n;
}

/* A byte offset that scales thread indices by multiples of the element size,
 * including through address multiplies, becomes an element index without a
 * shift per access. */
TEST(SharedByteOffsets, ExactElementIndex)
{
   nir_builder b = workgroup_shader("shared-exact-index");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *x = nir_ishl_imm(&b, nir_channel(&b, id, 0), 1);
   nir_def *y = nir_ishl_imm(&b, nir_channel(&b, id, 1), 1);
   nir_def *offset = nir_iadd(&b, nir_amul(&b, x, nir_imm_int(&b, 72)),
                              nir_amul(&b, y, nir_imm_int(&b, 4)));
   nir_store_shared(&b, nir_imm_int(&b, 0), offset, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_shared_bitsize(b.shader, true));
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 0u);
   nir_validate_shader(b.shader, "shared-exact-index result");
   ralloc_free(b.shader);
}

/* An odd scale still needs the shift. */
TEST(SharedByteOffsets, InexactElementIndex)
{
   nir_builder b = workgroup_shader("shared-inexact-index");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *offset = nir_amul(&b, nir_channel(&b, id, 0), nir_imm_int(&b, 6));
   nir_store_shared(&b, nir_imm_int(&b, 0), offset, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_shared_bitsize(b.shader, true));
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 1u);
   ralloc_free(b.shader);
}

static void
check_element_addend(bool bounded, unsigned addend, unsigned expected_base)
{
   nir_builder b = workgroup_shader("shared-element-addend");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, id, 0);
   if (!bounded)
      x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *row = nir_imul_imm(&b, x, 36);
   nir_def *col = nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                  nir_channel(&b, id, 1), nir_imm_int(&b, 1));
   nir_def *index =
      nir_u2u16(&b, nir_iadd(&b, nir_iadd_imm(&b, row, addend), col));
   nir_def *value = nir_load_shared(&b, 1, 32, index, .align_mul = 4);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(value);
   EXPECT_EQ(agx_nir_opt_shared_byte_offsets(b.shader), expected_base != 0);
   EXPECT_EQ(nir_intrinsic_base(intr), expected_base);
   if (expected_base) {
      /* The constant left the index: u2u16(row + col). */
      nir_scalar narrow = nir_scalar_resolved(intr->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(narrow));
      ASSERT_EQ(nir_scalar_alu_op(narrow), nir_op_u2u16);
      nir_scalar sum = nir_scalar_chase_alu_src(narrow, 0);
      ASSERT_TRUE(nir_scalar_is_alu(sum));
      ASSERT_EQ(nir_scalar_alu_op(sum), nir_op_iadd);
      for (unsigned s = 0; s < 2; ++s)
         EXPECT_FALSE(nir_scalar_is_const(nir_scalar_chase_alu_src(sum, s)));
   }
   nir_validate_shader(b.shader, "shared-element-addend result");
   ralloc_free(b.shader);
}

TEST(SharedByteOffsets, NestedElementAddend) { check_element_addend(true, 18, 72); }
TEST(SharedByteOffsets, NestedElementAddendTooLarge) { check_element_addend(true, 64, 0); }
TEST(SharedByteOffsets, NestedElementAddendUnbounded) { check_element_addend(false, 18, 0); }

TEST(SharedByteOffsets, G13xDynamicByteOffset)
{
   const struct {
      unsigned bits, add, mask;
      bool fold;
   } cases[] = {
      {8, 16, 63, false}, {16, 16, 255, false}, {32, 64, 255, true},
      {32, 16, 65519, true}, {32, 16, 65535, false},
      {32, 4, 255, false}, {32, 12, 7, false}, {32, 65520, 15, true},
      {32, 65536, 7, false},
   };

   for (const auto &c : cases) {
      for (bool store : {false, true}) {
         SCOPED_TRACE(::testing::Message() << c.bits << " bits, offset " << c.add
                                           << ", mask " << c.mask << ", store " << store);
         nir_builder b = workgroup_shader("G13X shared byte offset");
         nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                             .range = 4);
         nir_def *variable = nir_iand_imm(&b, v, c.mask);
         nir_def *offset = nir_u2u16(&b, nir_iadd_imm(&b, variable, c.add));
         nir_intrinsic_instr *intr = store
            ? nir_store_shared(&b, nir_imm_intN_t(&b, 0, c.bits), offset,
                               .align_mul = 1)
            : nir_def_as_intrinsic(nir_load_shared(&b, 1, c.bits, offset,
                                                    .align_mul = 1));
         EXPECT_EQ(agx_nir_opt_g13x_shared_offsets(b.shader), c.fold);
         EXPECT_EQ(nir_intrinsic_base(intr), c.fold ? c.add : 0);
         if (c.fold) {
            nir_def *base = nir_get_io_offset_src(intr)->ssa;
            ASSERT_TRUE(nir_def_is_alu(base));
            EXPECT_EQ(nir_def_as_alu(base)->op, nir_op_u2u16);
            EXPECT_EQ(nir_def_as_alu(base)->src[0].src.ssa, variable);
         } else {
            EXPECT_EQ(nir_get_io_offset_src(intr)->ssa, offset);
         }
         nir_validate_shader(b.shader, "G13X shared byte offset");
         ralloc_free(b.shader);
      }
   }
}

TEST(SharedByteOffsets, G13xFixedByteOffset)
{
   for (unsigned bytes : {0u, 12u, 16u, 1024u, 65520u, 65532u}) {
      SCOPED_TRACE(bytes);
      nir_builder b = workgroup_shader("G13X fixed byte offset");
      nir_def *offset = nir_imm_intN_t(&b, bytes, 16);
      nir_def *value = nir_load_shared(&b, 4, 32, offset, .align_mul = 4);
      nir_intrinsic_instr *store =
         nir_store_shared(&b, value, offset, .align_mul = 4);
      bool fold = bytes > 0 && bytes % 16 == 0;
      EXPECT_EQ(agx_nir_opt_g13x_shared_offsets(b.shader), fold);
      for (auto *intr : {nir_def_as_intrinsic(value), store}) {
         EXPECT_EQ(nir_intrinsic_base(intr), fold ? bytes : 0);
         EXPECT_EQ(nir_src_as_uint(*nir_get_io_offset_src(intr)), fold ? 0 : bytes);
      }
      EXPECT_FALSE(agx_nir_opt_g13x_shared_offsets(b.shader));
      nir_validate_shader(b.shader, "G13X fixed byte offset");
      ralloc_free(b.shader);
   }
}

/* Aligned 2x16-bit shared loads widen to one 32-bit shared load plus unpack,
 * both with and without a foldable G13X 16-byte displacement; unaligned 2x16
 * loads stay untouched. */
TEST(SharedByteOffsets, G13xWiden16x2Load)
{
   const struct {
      unsigned add;
      unsigned align_mul;
      bool expect_progress;
      unsigned expect_base;
   } cases[] = {
      {32, 4, true, 32},
      {4, 4, true, 0},
      {32, 2, false, 0},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "add=" << c.add << " align=" << c.align_mul);
      nir_builder b = workgroup_shader("G13X widen 16x2");
      nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 4);
      nir_def *variable = nir_iand_imm(&b, v, 255);
      nir_def *offset = nir_u2u16(&b, nir_iadd_imm(&b, variable, c.add));
      nir_def *pair = nir_load_shared(&b, 2, 16, offset,
                                      .align_mul = c.align_mul);
      nir_store_global(&b, pair, nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_EQ(agx_nir_opt_g13x_shared_offsets(b.shader), c.expect_progress);
      nir_opt_dce(b.shader);

      unsigned load32 = 0, load16 = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_shared)
                  continue;
               if (intr->def.bit_size == 32) {
                  load32++;
                  EXPECT_EQ(nir_intrinsic_base(intr), c.expect_base);
               } else if (intr->def.bit_size == 16) {
                  load16++;
               }
            }
         }
      }
      EXPECT_EQ(load32, c.expect_progress ? 1u : 0u);
      EXPECT_EQ(load16, c.expect_progress ? 0u : 1u);
      nir_validate_shader(b.shader, "G13X widen 16x2 result");
      ralloc_free(b.shader);
   }
}

/* Deep bitwise/shift bounds around imadshl_agx still prove no u16 wrap so
 * G13X folds constant 16-byte displacements. */
TEST(SharedByteOffsets, G13xDeepBitwiseTermBound)
{
   nir_builder b = workgroup_shader("G13X deep bitwise bound");
   nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                       .range = 4);
   nir_def *lo = nir_ubitfield_extract_imm(&b, v, 0, 6);
   nir_def *hi = nir_ishl_imm(&b, nir_ushr_imm(&b, nir_iand_imm(&b, v, 0x3ff), 6), 6);
   nir_def *comb = nir_ior(&b, hi, lo);
   nir_def *scaled =
      nir_imadshl_agx(&b, comb, nir_imm_int(&b, 4), lo, nir_imm_int(&b, 2));
   nir_def *offset = nir_u2u16(&b, nir_iadd_imm(&b, scaled, 64));
   nir_intrinsic_instr *load =
      nir_def_as_intrinsic(nir_load_shared(&b, 1, 32, offset, .align_mul = 4));
   nir_store_global(&b, &load->def, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_g13x_shared_offsets(b.shader));
   EXPECT_EQ(nir_intrinsic_base(load), 64);
   nir_validate_shader(b.shader, "G13X deep bitwise bound result");
   ralloc_free(b.shader);
}
