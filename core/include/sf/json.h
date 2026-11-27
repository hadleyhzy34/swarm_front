#pragma once
// Minimal JSON reader for data files (unit types, factions, scenarios): no dependencies, read-only.
// Supports the full JSON grammar (objects, arrays, strings with escapes incl. \uXXXX, numbers, true/false/null).
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sf {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    static Json parse(const std::string& text, std::string* error = nullptr);  // Null + error on failure

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_array() const { return type_ == Type::Array; }

    // Typed accessors with defaults (no throwing): wrong type or missing key returns the default.
    double num(double def = 0.0) const { return type_ == Type::Number ? number_ : def; }
    bool boolean(bool def = false) const { return type_ == Type::Bool ? bool_ : def; }
    const std::string& str() const { return string_; }
    std::string str(const std::string& def) const { return type_ == Type::String ? string_ : def; }

    bool has(const std::string& key) const;
    const Json& operator[](const std::string& key) const;  // Null if missing
    const Json& operator[](size_t i) const;                // Null if out of range
    size_t size() const;
    const std::vector<std::pair<std::string, Json>>& items() const { return object_; }  // file order
    const std::vector<Json>& elements() const { return array_; }

    // Convenience: obj.get_num("speed", 3.0) etc.
    double get_num(const std::string& key, double def) const { return (*this)[key].num(def); }
    bool get_bool(const std::string& key, bool def) const { return (*this)[key].boolean(def); }
    std::string get_str(const std::string& key, const std::string& def) const { return (*this)[key].str(def); }

private:
    friend class JsonParser;
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Json> array_;
    std::vector<std::pair<std::string, Json>> object_;
};

}  // namespace sf
