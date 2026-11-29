/* Compute the magnitude of interleaved IEEE float32 real/imaginary pairs.
 * Scale the integer significands before floating-point arithmetic so Gaudi2's
 * flush-to-zero behavior cannot lose subnormal inputs or outputs. Resolve the
 * final midpoint with squared integers and round ties to the even FP32 word.
 */
static inline float64 aligned_significand(uint64 bits, uint64 common_exponent)
{
    uint64 exponent = v_u32_shr_b(bits, 23);
    uint64 leading = v_u32_sel_eq_u32_b(exponent, 0u, 0u, 0x800000u);
    uint64 mantissa = v_u32_or_b(v_u32_and_b(bits, 0x7fffffu), leading);
    uint64 distance = common_exponent - v_u32_max_b(exponent, 1u);
    // At this distance the smaller component contributes less than one output ULP.
    uint64 power = 127u - v_u32_min_b(distance, 60u);
    return v_f32_mul_b(v_convert_u32_to_f32_b(mantissa), as_float64(v_u32_shl_b(power, 23)));
}

static inline float64 square_root(float64 value, float64 error)
{
    // All nonzero inputs here lie in [1, 2^49). Two Newton steps, then a
    // reciprocal-square-root correction and a final square-root residual.
    value = v_f32_sel_eq_f32_b(value, 0.0f, 1.0f, value);
    float64 inverse = as_float64(0x5f375a86u - v_u32_shr_b(as_uint64(value), 1));
    float64 negative_half = v_f32_mul_b(value, -0.5f);
    inverse = v_f32_mul_b(inverse, v_f32_mac_b(negative_half, v_f32_mul_b(inverse, inverse), 1.5f));
    inverse = v_f32_mul_b(inverse, v_f32_mac_b(negative_half, v_f32_mul_b(inverse, inverse), 1.5f));
    float64 remainder = v_f32_mac_b(-v_f32_mul_b(value, inverse), inverse, 1.0f);
    inverse = v_f32_mac_b(v_f32_mul_b(inverse, 0.5f), remainder, inverse);
    float64 root = v_f32_mul_b(value, inverse);
    remainder = v_f32_add_b(v_f32_mac_b(-root, root, value), error);
    return v_f32_mac_b(v_f32_mul_b(inverse, 0.5f), remainder, root);
}

// Each 32-bit multiplier returns the low and high words for all 64 lanes.
static inline uint64 compare_squared_midpoint(uint128 square, uint64 fraction, uint64 midpoint)
{
    uint128 boundary = v_u32_mul_b(midpoint, midpoint);
    // Return 0, 1, or 2 for below, equal, or above the squared midpoint.
    uint64 low = v_u32_sel_grt_u32_b(square.v1, boundary.v1, 2u, 0u);
    uint64 on_integer = v_u32_sel_eq_u32_b(fraction, 0u, 1u, 2u);
    low = v_u32_sel_eq_u32_b(square.v1, boundary.v1, on_integer, low);
    uint64 ordered = v_u32_sel_grt_u32_b(square.v2, boundary.v2, 2u, 0u);
    return v_u32_sel_eq_u32_b(square.v2, boundary.v2, low, ordered);
}

static inline uint64 significand(uint64 bits)
{
    uint64 fraction = v_u32_and_b(bits, 0x7fffffu);
    return v_u32_sel_less_u32_b(bits, 0x800000u, fraction, v_u32_or_b(fraction, 0x800000u));
}

static inline float64 magnitude(float64 real, float64 imag)
{
    uint64 a = v_u32_and_b(as_uint64(real), 0x7fffffffu);
    uint64 b = v_u32_and_b(as_uint64(imag), 0x7fffffffu);
    uint64 largest = v_u32_max_b(a, b);
    uint64 common = v_u32_max_b(v_u32_shr_b(largest, 23), 1u);
    float64 ar = aligned_significand(a, common);
    float64 ai = aligned_significand(b, common);
    // Approximate the norm to one rounding interval. Correct its last bit
    // below using the exact squared midpoints between adjacent outputs.
    float64 hi = v_f32_max_b(ar, ai), lo = v_f32_min_b(ar, ai);
    float64 h2 = v_f32_mul_b(hi, hi), l2 = v_f32_mul_b(lo, lo);
    float64 sum = v_f32_add_b(h2, l2);
    float64 error = v_f32_add_b(v_f32_sub_b(h2, sum), l2);
    error = v_f32_add_b(error, v_f32_mac_b(hi, hi, -h2));
    error = v_f32_add_b(error, v_f32_mac_b(lo, lo, -l2));
    float64 root = square_root(sum, error);

    // In units of the largest component's integer significand, the rounded
    // output spacing is one through 2^24 and two above that boundary.
    uint64 count = v_convert_f32_to_u32_b(root, SW_RHNE);
    uint64 smaller = v_u32_min_b(a, b);
    uint64 distance = common - v_u32_max_b(v_u32_shr_b(smaller, 23), 1u);
    uint64 shift = v_u32_shl_b(v_u32_min_b(distance, 12u), 1);
    // Four times the squared norm, in units of the larger significand. Shift
    // the smaller square with a sticky remainder so equality is an exact tie.
    uint64 mh = v_u32_shl_b(significand(largest), 1);
    uint64 ml = v_u32_shl_b(significand(smaller), 1);
    uint128 big = v_u32_mul_b(mh, mh);
    uint128 small = v_u32_mul_b(ml, ml);
    uint64 fraction = v_u32_and_b(small.v1, v_u32_shl_b(1u, as_int64(shift)) - 1u);
    uint64 bottom = v_u32_or_b(v_u32_shr_b(small.v1, as_int64(shift)),
                               v_u32_shl_b(small.v2, as_int64(32u - shift)));
    bottom = v_u32_sel_eq_u32_b(shift, 0u, small.v1, bottom);
    uint128 square;
    square.v1 = big.v1 + bottom;
    uint64 carry = v_u32_sel_less_u32_b(square.v1, big.v1, 1u, 0u);
    square.v2 = big.v2 + v_u32_shr_b(small.v2, as_int64(shift)) + carry;
    uint64 step_up = v_u32_sel_geq_u32_b(count, 0x1000000u, 2u, 1u);
    uint64 step_down = v_u32_sel_grt_u32_b(count, 0x1000000u, 2u, 1u);
    uint64 upper = compare_squared_midpoint(square, fraction, count + count + step_up);
    uint64 lower = compare_squared_midpoint(square, fraction, count + count - step_down);
    uint64 up_tie = v_u32_sel_eq_u32_b(v_u32_and_b(count, step_up), 0u, count, count + step_up);
    uint64 down_tie = v_u32_sel_eq_u32_b(v_u32_and_b(count, step_down), 0u, count, count - step_down);
    uint64 adjusted = v_u32_sel_eq_u32_b(upper, 2u, count + step_up, count);
    adjusted = v_u32_sel_eq_u32_b(upper, 1u, up_tie, adjusted);
    adjusted = v_u32_sel_eq_u32_b(lower, 0u, count - step_down, adjusted);
    adjusted = v_u32_sel_eq_u32_b(lower, 1u, down_tie, adjusted);
    uint64 low = adjusted + v_u32_shl_b(common - 1u,23);
    uint64 high = v_u32_shr_b(adjusted,1) + v_u32_shl_b(common,23);
    uint64 restored = v_u32_sel_geq_u32_b(adjusted,0x1000000u,high,low);
    restored = v_u32_min_b(restored,0x7f800000u);
    // At a gap of at least 13 exponent bits, the increment is strictly below
    // half an ULP of the largest component.
    restored = v_u32_sel_geq_u32_b(distance, 13u, largest, restored);
    restored = v_u32_sel_eq_u32_b(largest, 0u, 0u, restored);
    restored = v_u32_sel_grt_u32_b(largest, 0x7f800000u, 0x7fc00000u, restored);
    restored = v_u32_sel_eq_u32_b(a, 0x7f800000u, 0x7f800000u, restored);
    restored = v_u32_sel_eq_u32_b(b, 0x7f800000u, 0x7f800000u, restored);
    return as_float64(restored);
}

/* Transfer original lane bit 0 to lane bit 5. The lower half then contains
 * real components in order and the upper half contains imaginary components. */
static inline float64 separate(float64 x, uint64 lanes)
{
    uint64 differing = v_u32_xor_b(lanes, v_u32_shr_b(lanes, 1));
    float64 moved = as_float64(v_element_shift_xor_i32(v_element_shift_xor_i32(as_int64(x),1),2));
    x = v_f32_sel_eq_u32_b(v_u32_and_b(differing,1u),0u,x,moved);
    moved = as_float64(v_element_shift_xor_i32(v_element_shift_xor_i32(as_int64(x),2),4));
    x = v_f32_sel_eq_u32_b(v_u32_and_b(differing,2u),0u,x,moved);
    moved = as_float64(v_element_shift_xor_i32(v_element_shift_xor_i32(as_int64(x),4),8));
    x = v_f32_sel_eq_u32_b(v_u32_and_b(differing,4u),0u,x,moved);
    moved = as_float64(v_element_shift_xor_i32(as_int64(x),8));
    moved = v_f32_mov_dual_group_all_b(moved,0xffffffff,1,0,3,2,SW_MDG_ALL,moved);
    x = v_f32_sel_eq_u32_b(v_u32_and_b(differing,8u),0u,x,moved);
    moved = v_f32_mov_dual_group_all_b(x,0xffffffff,3,2,1,0,SW_MDG_ALL,x);
    return v_f32_sel_eq_u32_b(v_u32_and_b(differing,16u),0u,x,moved);
}

void main(tensor pair, tensor output)
{
    uint64 lanes = read_lane_id_4b_b();
    int start = get_index_space_offset()[0];
    int limit = start + get_index_space_size()[0];
    for (int tile = start; tile < limit; tile++) {
        int5 pos = {tile * 128, 0, 0, 0, 0};
        float64 a = separate(v_f32_ld_tnsr_b(pos, pair),lanes);
        pos[0] += 64;
        float64 b = separate(v_f32_ld_tnsr_b(pos, pair),lanes);
        float64 re = v_f32_mov_dual_group_b(b,0xffffffff,0,2,MkWr(1,1),a);
        re = v_f32_mov_dual_group_b(b,0xffffffff,1,3,MkWr(1,1),re);
        float64 im = v_f32_mov_dual_group_b(a,0xffffffff,2,0,MkWr(1,1),b);
        im = v_f32_mov_dual_group_b(a,0xffffffff,3,1,MkWr(1,1),im);
        pos[0] = tile * 64;
        v_f32_st_tnsr(pos, output, magnitude(re,im));
    }
}
