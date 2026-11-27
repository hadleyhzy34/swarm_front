#pragma once
// Small, dependency-free math helpers for the simulation core.
#include <cmath>
#include <cstdint>

namespace sf {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}

    constexpr Vec2 operator+(Vec2 o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(Vec2 o) const { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(float s) const { return {x * s, y * s}; }
    constexpr Vec2 operator/(float s) const { return {x / s, y / s}; }
    Vec2& operator+=(Vec2 o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(Vec2 o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(float s) { x *= s; y *= s; return *this; }
    constexpr bool operator==(const Vec2& o) const { return x == o.x && y == o.y; }

    float length() const { return std::sqrt(x * x + y * y); }
    constexpr float length_sq() const { return x * x + y * y; }
    Vec2 normalized() const {
        float l = length();
        return l > 1e-6f ? Vec2{x / l, y / l} : Vec2{0.0f, 0.0f};
    }
    constexpr float dot(Vec2 o) const { return x * o.x + y * o.y; }
    constexpr float cross(Vec2 o) const { return x * o.y - y * o.x; }
    constexpr Vec2 perp() const { return {-y, x}; }
};

inline float dist(Vec2 a, Vec2 b) { return (a - b).length(); }
inline float dist_sq(Vec2 a, Vec2 b) { return (a - b).length_sq(); }

inline float wrap_angle(float a) {
    while (a > kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

inline Vec2 dir_from_angle(float a) { return {std::cos(a), std::sin(a)}; }
inline float angle_of(Vec2 v) { return std::atan2(v.y, v.x); }

template <typename T>
constexpr T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline float lerp(float a, float b, float t) { return a + (b - a) * t; }

inline float smoothstep(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// PCG32: small, fast, deterministic RNG. All gameplay randomness goes through this
// so that a (seed, command stream) pair always reproduces the same game.
class Rng {
public:
    explicit Rng(uint64_t seed = 0x853c49e6748fea9bULL, uint64_t seq = 0xda3e39cb94b95bdbULL) { reseed(seed, seq); }

    void reseed(uint64_t seed, uint64_t seq = 0xda3e39cb94b95bdbULL) {
        state_ = 0u;
        inc_ = (seq << 1u) | 1u;
        next_u32();
        state_ += seed;
        next_u32();
    }

    uint32_t next_u32() {
        uint64_t old = state_;
        state_ = old * 6364136223846793005ULL + inc_;
        uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }

    // [0, 1)
    float next_float() { return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f); }
    float range(float lo, float hi) { return lo + (hi - lo) * next_float(); }
    int range_int(int lo, int hi_exclusive) {
        return lo + static_cast<int>(next_u32() % static_cast<uint32_t>(hi_exclusive - lo));
    }
    // Approximate standard normal (sum of uniforms), cheap and deterministic.
    float gaussian() {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += next_float();
        return (s - 2.0f) * 1.7320508f;
    }

private:
    uint64_t state_ = 0;
    uint64_t inc_ = 0;
};

// Stateless hash for procedural generation (value noise).
inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float hash_2d(int x, int y, uint32_t seed) {
    uint32_t h = hash_u32(static_cast<uint32_t>(x) * 73856093U ^ static_cast<uint32_t>(y) * 19349663U ^ seed * 83492791U);
    return static_cast<float>(h & 0xFFFFFF) / 16777215.0f;
}

inline float value_noise(float x, float y, uint32_t seed) {
    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    float fx = x - static_cast<float>(x0);
    float fy = y - static_cast<float>(y0);
    float sx = fx * fx * (3.0f - 2.0f * fx);
    float sy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash_2d(x0, y0, seed), b = hash_2d(x0 + 1, y0, seed);
    float c = hash_2d(x0, y0 + 1, seed), d = hash_2d(x0 + 1, y0 + 1, seed);
    return lerp(lerp(a, b, sx), lerp(c, d, sx), sy);
}

inline float fbm(float x, float y, uint32_t seed, int octaves = 4) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * value_noise(x, y, seed + static_cast<uint32_t>(i) * 1013U);
        norm += amp;
        x *= 2.03f; y *= 2.03f; amp *= 0.5f;
    }
    return sum / norm;
}

}  // namespace sf
