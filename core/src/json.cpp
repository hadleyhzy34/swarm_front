#include "sf/json.h"

#include <cstdlib>
#include <string>

namespace sf {

namespace {
const Json& null_json() {
    static const Json n;
    return n;
}
}  // namespace

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    Json run(std::string* error) {
        Json v;
        skip();
        if (!value(v)) return fail(error);
        skip();
        if (i_ != s_.size()) {
            err_ = "trailing characters";
            return fail(error);
        }
        return v;
    }

private:
    Json fail(std::string* error) {
        if (error) *error = err_ + " at offset " + std::to_string(i_);
        return Json{};
    }
    void skip() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }
    bool expect(const char* lit) {
        size_t n = 0;
        while (lit[n]) ++n;
        if (s_.compare(i_, n, lit) != 0) { err_ = std::string("expected '") + lit + "'"; return false; }
        i_ += n;
        return true;
    }
    bool value(Json& v) {
        if (i_ >= s_.size()) { err_ = "unexpected end"; return false; }
        if (++depth_ > 256) { err_ = "nesting too deep"; return false; }
        bool ok = false;
        const char c = s_[i_];
        if (c == '{') ok = object(v);
        else if (c == '[') ok = array(v);
        else if (c == '"') { v.type_ = Json::Type::String; ok = string(v.string_); }
        else if (c == 't') { v.type_ = Json::Type::Bool; v.bool_ = true; ok = expect("true"); }
        else if (c == 'f') { v.type_ = Json::Type::Bool; v.bool_ = false; ok = expect("false"); }
        else if (c == 'n') { v.type_ = Json::Type::Null; ok = expect("null"); }
        else ok = number(v);
        --depth_;
        return ok;
    }
    bool object(Json& v) {
        v.type_ = Json::Type::Object;
        ++i_;
        skip();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        while (true) {
            skip();
            std::string key;
            if (i_ >= s_.size() || s_[i_] != '"') { err_ = "expected object key"; return false; }
            if (!string(key)) return false;
            skip();
            if (i_ >= s_.size() || s_[i_] != ':') { err_ = "expected ':'"; return false; }
            ++i_;
            skip();
            Json child;
            if (!value(child)) return false;
            v.object_.emplace_back(std::move(key), std::move(child));
            skip();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            err_ = "expected ',' or '}'";
            return false;
        }
    }
    bool array(Json& v) {
        v.type_ = Json::Type::Array;
        ++i_;
        skip();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        while (true) {
            skip();
            Json child;
            if (!value(child)) return false;
            v.array_.push_back(std::move(child));
            skip();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            err_ = "expected ',' or ']'";
            return false;
        }
    }
    static void utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    bool hex4(unsigned& cp) {
        if (i_ + 4 > s_.size()) { err_ = "short \\u escape"; return false; }
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = s_[i_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else { err_ = "bad \\u escape"; return false; }
        }
        return true;
    }
    bool string(std::string& out) {
        ++i_;  // opening quote
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (i_ >= s_.size()) break;
            const char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 1 < s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        i_ += 2;
                        unsigned lo;
                        if (!hex4(lo)) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                } break;
                default: err_ = "bad escape"; return false;
            }
        }
        err_ = "unterminated string";
        return false;
    }
    bool number(Json& v) {
        const char* begin = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(begin, &end);
        if (end == begin) { err_ = "unexpected character"; return false; }
        i_ += static_cast<size_t>(end - begin);
        v.type_ = Json::Type::Number;
        v.number_ = d;
        return true;
    }

    const std::string& s_;
    size_t i_ = 0;
    int depth_ = 0;
    std::string err_;
};

Json Json::parse(const std::string& text, std::string* error) { return JsonParser(text).run(error); }

bool Json::has(const std::string& key) const {
    if (type_ != Type::Object) return false;
    for (const auto& kv : object_)
        if (kv.first == key) return true;
    return false;
}

const Json& Json::operator[](const std::string& key) const {
    if (type_ == Type::Object)
        for (const auto& kv : object_)
            if (kv.first == key) return kv.second;
    return null_json();
}

const Json& Json::operator[](size_t i) const {
    return type_ == Type::Array && i < array_.size() ? array_[i] : null_json();
}

size_t Json::size() const {
    return type_ == Type::Array ? array_.size() : (type_ == Type::Object ? object_.size() : 0);
}

}  // namespace sf
