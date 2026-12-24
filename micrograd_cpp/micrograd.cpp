#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>
using namespace std;

class Value {
private:
    struct Node {
        double data;
        double grad = 0.0;
        std::function<void()> backward = []() {};
        std::vector<std::shared_ptr<Node>> prev;
        std::string op;

        Node(double data, std::vector<std::shared_ptr<Node>> children = {}, std::string op = "")
            : data(data), prev(std::move(children)), op(std::move(op)) {}
    };

    std::shared_ptr<Node> node;

    // Private constructor to wrap an existing Node
    explicit Value(std::shared_ptr<Node> n) : node(std::move(n)) {}

public:
    // Constructors (allows implicit conversion from double/int, e.g., Value(2.0) + 3.0)
    Value(double data) : node(std::make_shared<Node>(data)) {}

    // Accessors
    double data() const { return node->data; }
    double& data() { return node->data; }
    double grad() const { return node->grad; }
    double& grad() { return node->grad; }

    // Addition
    Value operator+(const Value& other) const {
        auto out = std::make_shared<Node>(
            node->data + other.node->data,
            std::vector<std::shared_ptr<Node>>{node, other.node},
            "+"
        );

        auto self_node = node;
        auto other_node = other.node;
        out->backward = [self_node, other_node, out]() {
            self_node->grad += out->grad;
            other_node->grad += out->grad;
        };

        return Value(out);
    }

    // Multiplication
    Value operator*(const Value& other) const {
        auto out = std::make_shared<Node>(
            node->data * other.node->data,
            std::vector<std::shared_ptr<Node>>{node, other.node},
            "*"
        );

        auto self_node = node;
        auto other_node = other.node;
        out->backward = [self_node, other_node, out]() {
            self_node->grad += other_node->data * out->grad;
            other_node->grad += self_node->data * out->grad;
        };

        return Value(out);
    }

    // Power
    Value pow(double exponent) const {
        auto out = std::make_shared<Node>(
            std::pow(node->data, exponent),
            std::vector<std::shared_ptr<Node>>{node},
            "**" + std::to_string(exponent)
        );

        auto self_node = node;
        out->backward = [self_node, exponent, out]() {
            self_node->grad += (exponent * std::pow(self_node->data, exponent - 1.0)) * out->grad;
        };

        return Value(out);
    }

    // ReLU activation
    Value relu() const {
        double val = (node->data < 0.0) ? 0.0 : node->data;
        auto out = std::make_shared<Node>(
            val,
            std::vector<std::shared_ptr<Node>>{node},
            "ReLU"
        );

        auto self_node = node;
        out->backward = [self_node, out]() {
            self_node->grad += (out->data > 0.0 ? 1.0 : 0.0) * out->grad;
        };

        return Value(out);
    }

    // Negation, subtraction, division
    Value operator-() const {
        return (*this) * Value(-1.0);
    }

    Value operator-(const Value& other) const {
        return (*this) + (-other);
    }

    Value operator/(const Value& other) const {
        return (*this) * other.pow(-1.0);
    }

    // Reverse operators (for scalar op Value, e.g., 2.0 + x, 2.0 * x, 2.0 / x)
    friend Value operator+(double lhs, const Value& rhs) {
        return Value(lhs) + rhs;
    }

    friend Value operator-(double lhs, const Value& rhs) {
        return Value(lhs) + (-rhs);
    }

    friend Value operator*(double lhs, const Value& rhs) {
        return Value(lhs) * rhs;
    }

    friend Value operator/(double lhs, const Value& rhs) {
        return Value(lhs) * rhs.pow(-1.0);
    }

    // Backpropagation via topological sort
    void backward() {
        std::vector<std::shared_ptr<Node>> topo;
        std::set<Node*> visited;

        std::function<void(std::shared_ptr<Node>)> build_topo = [&](std::shared_ptr<Node> v) {
            if (visited.find(v.get()) == visited.end()) {
                visited.insert(v.get());
                for (const auto& child : v->prev) {
                    build_topo(child);
                }
                topo.push_back(v);
            }
        };

        build_topo(node);

        node->grad = 1.0;
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            (*it)->backward();
        }
    }

    // Equivalent of Python's __repr__
    friend std::ostream& operator<<(std::ostream& os, const Value& v) {
        os << "Value(data=" << v.node->data << ", grad=" << v.node->grad << ")";
        return os;
    }
};

#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>
using namespace std;

class Value {
private:
    struct Node {
        double data;
        double grad = 0.0;
        std::function<void()> backward = []() {};
        std::vector<std::shared_ptr<Node>> prev;
        std::string op;

        Node(double data, std::vector<std::shared_ptr<Node>> children = {}, std::string op = "")
            : data(data), prev(std::move(children)), op(std::move(op)) {}
    };

    std::shared_ptr<Node> node;

    // Private constructor to wrap an existing Node
    explicit Value(std::shared_ptr<Node> n) : node(std::move(n)) {}

public:
    // Constructors (allows implicit conversion from double/int, e.g., Value(2.0) + 3.0)
    Value(double data) : node(std::make_shared<Node>(data)) {}

    // Accessors
    double data() const { return node->data; }
    double& data() { return node->data; }
    double grad() const { return node->grad; }
    double& grad() { return node->grad; }

    // Addition
    Value operator+(const Value& other) const {
        auto out = std::make_shared<Node>(
            node->data + other.node->data,
            std::vector<std::shared_ptr<Node>>{node, other.node},
            "+"
        );

        auto self_node = node;
        auto other_node = other.node;
        out->backward = [self_node, other_node, out]() {
            self_node->grad += out->grad;
            other_node->grad += out->grad;
        };

        return Value(out);
    }

    // Multiplication
    Value operator*(const Value& other) const {
        auto out = std::make_shared<Node>(
            node->data * other.node->data,
            std::vector<std::shared_ptr<Node>>{node, other.node},
            "*"
        );

        auto self_node = node;
        auto other_node = other.node;
        out->backward = [self_node, other_node, out]() {
            self_node->grad += other_node->data * out->grad;
            other_node->grad += self_node->data * out->grad;
        };

        return Value(out);
    }

    // Power
    Value pow(double exponent) const {
        auto out = std::make_shared<Node>(
            std::pow(node->data, exponent),
            std::vector<std::shared_ptr<Node>>{node},
            "**" + std::to_string(exponent)
        );

        auto self_node = node;
        out->backward = [self_node, exponent, out]() {
            self_node->grad += (exponent * std::pow(self_node->data, exponent - 1.0)) * out->grad;
        };

        return Value(out);
    }

    // ReLU activation
    Value relu() const {
        double val = (node->data < 0.0) ? 0.0 : node->data;
        auto out = std::make_shared<Node>(
            val,
            std::vector<std::shared_ptr<Node>>{node},
            "ReLU"
        );

        auto self_node = node;
        out->backward = [self_node, out]() {
            self_node->grad += (out->data > 0.0 ? 1.0 : 0.0) * out->grad;
        };

        return Value(out);
    }

    // Negation, subtraction, division
    Value operator-() const {
        return (*this) * Value(-1.0);
    }

    Value operator-(const Value& other) const {
        return (*this) + (-other);
    }

    Value operator/(const Value& other) const {
        return (*this) * other.pow(-1.0);
    }

    // Reverse operators (for scalar op Value, e.g., 2.0 + x, 2.0 * x, 2.0 / x)
    friend Value operator+(double lhs, const Value& rhs) {
        return Value(lhs) + rhs;
    }

    friend Value operator-(double lhs, const Value& rhs) {
        return Value(lhs) + (-rhs);
    }

    friend Value operator*(double lhs, const Value& rhs) {
        return Value(lhs) * rhs;
    }

    friend Value operator/(double lhs, const Value& rhs) {
        return Value(lhs) * rhs.pow(-1.0);
    }

    // Backpropagation via topological sort
    void backward() {
        std::vector<std::shared_ptr<Node>> topo;
        std::set<Node*> visited;

        std::function<void(std::shared_ptr<Node>)> build_topo = [&](std::shared_ptr<Node> v) {
            if (visited.find(v.get()) == visited.end()) {
                visited.insert(v.get());
                for (const auto& child : v->prev) {
                    build_topo(child);
                }
                topo.push_back(v);
            }
        };

        build_topo(node);

        node->grad = 1.0;
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            (*it)->backward();
        }
    }

    // Equivalent of Python's __repr__
    friend std::ostream& operator<<(std::ostream& os, const Value& v) {
        os << "Value(data=" << v.node->data << ", grad=" << v.node->grad << ")";
        return os;
    }
};

// --- Example Usage ---
// int main() {
//     Value a(-4.0);
//     Value b(2.0);
//     Value c(10);
//     Value d = a * b + c;
//     d.backward();
//     cout<<a;
//     return 0;
// }