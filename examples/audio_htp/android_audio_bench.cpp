// On-device audio pipeline benchmark: QNN HTP and ORT CPU in one process.
#include <QnnInterface.h>
#include <System/QnnSystemInterface.h>
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void check(Qnn_ErrorHandle_t result, const char* action) {
    if (result != QNN_SUCCESS) throw std::runtime_error(std::string(action) + ": " + std::to_string(result));
}

struct Tensor {
    enum Type { F32, I32, I64 } type;
    std::vector<int64_t> shape;
    std::vector<float> f;
    std::vector<int32_t> i32;
    std::vector<int64_t> i64;

    size_t count() const {
        size_t result = 1;
        for (auto dim : shape) result *= static_cast<size_t>(dim);
        return result;
    }
    static Tensor zeros(std::vector<int64_t> shape, Type type) {
        Tensor result{type, std::move(shape), {}, {}, {}};
        const size_t n = result.count();
        if (type == F32) result.f.assign(n, 0);
        else if (type == I32) result.i32.assign(n, 0);
        else result.i64.assign(n, 0);
        return result;
    }
};

struct Buffer {
    std::string name;
    std::vector<int64_t> shape;
    enum Type { Float, Half, U8, U16, I8, I16, I32, I64, U32 } type;
    float scale = 1;
    int32_t offset = 0;
    size_t count;
    size_t bytes;
    std::vector<uint64_t> storage;

    Buffer(std::string name, std::vector<int64_t> shape, Type type)
        : name(std::move(name)), shape(std::move(shape)), type(type) {
        const size_t width[] = {4, 2, 1, 2, 1, 2, 4, 8, 4};
        count = 1;
        for (auto dim : this->shape) {
            if (dim < 1 || static_cast<uint64_t>(dim) > UINT32_MAX / count)
                throw std::runtime_error("Expected fixed nonempty tensor: " + this->name);
            count *= static_cast<size_t>(dim);
        }
        bytes = count * width[type];
        if (bytes > UINT32_MAX) throw std::runtime_error("Tensor too large: " + this->name);
        storage.resize((bytes + 7) / 8);
    }

    bool integer() const { return type == I32 || type == I64 || type == U32; }

    template<typename T> static T clampValue(double value) {
        return static_cast<T>(std::clamp(value, static_cast<double>(std::numeric_limits<T>::min()),
                                         static_cast<double>(std::numeric_limits<T>::max())));
    }

    void setRaw(const void* data, size_t size) {
        if (size != bytes) throw std::runtime_error("Raw tensor size mismatch: " + name);
        std::memcpy(storage.data(), data, bytes);
    }

    const void* raw() const { return storage.data(); }

    void set(const Tensor& tensor) {
        if (tensor.count() != count) throw std::runtime_error("Tensor size mismatch: " + name + " " +
            std::to_string(tensor.count()) + " vs " + std::to_string(count));
        if (type == Float) {
            std::memcpy(storage.data(), tensor.f.data(), bytes);
            return;
        }
        if (type == I64) {
            std::memcpy(storage.data(), tensor.i64.data(), bytes);
            return;
        }
        if (type == I32) {
            std::memcpy(storage.data(), tensor.i32.data(), bytes);
            return;
        }
        if (tensor.f.size() != count) throw std::runtime_error("Expected float tensor: " + name);
        for (size_t index = 0; index < count; ++index) {
            const double value = std::round(static_cast<double>(tensor.f[index]) / scale) - offset;
            switch (type) {
                case U8: reinterpret_cast<uint8_t*>(storage.data())[index] = clampValue<uint8_t>(value); break;
                case U16: reinterpret_cast<uint16_t*>(storage.data())[index] = clampValue<uint16_t>(value); break;
                case I8: reinterpret_cast<int8_t*>(storage.data())[index] = clampValue<int8_t>(value); break;
                case I16: reinterpret_cast<int16_t*>(storage.data())[index] = clampValue<int16_t>(value); break;
                case U32: reinterpret_cast<uint32_t*>(storage.data())[index] = clampValue<uint32_t>(value); break;
                default: throw std::runtime_error("Unsupported quantized input: " + name);
            }
        }
    }

    Tensor get() const {
        Tensor result;
        result.shape = shape;
        if (type == Float || type == Half) {
            result.type = Tensor::F32;
            result.f.resize(count);
            if (type == Float) std::memcpy(result.f.data(), storage.data(), bytes);
            else {
                const auto* values = reinterpret_cast<const _Float16*>(storage.data());
                for (size_t i = 0; i < count; ++i) result.f[i] = static_cast<float>(values[i]);
            }
            return result;
        }
        if (type == I64) {
            result.type = Tensor::I64;
            result.i64.resize(count);
            std::memcpy(result.i64.data(), storage.data(), bytes);
            return result;
        }
        if (type == I32 || type == U32) {
            result.type = Tensor::I32;
            result.i32.resize(count);
            std::memcpy(result.i32.data(), storage.data(), bytes);
            return result;
        }
        result.type = Tensor::F32;
        result.f.resize(count);
        for (size_t i = 0; i < count; ++i) {
            int64_t value = 0;
            switch (type) {
                case U8: value = reinterpret_cast<const uint8_t*>(storage.data())[i]; break;
                case U16: value = reinterpret_cast<const uint16_t*>(storage.data())[i]; break;
                case I8: value = reinterpret_cast<const int8_t*>(storage.data())[i]; break;
                case I16: value = reinterpret_cast<const int16_t*>(storage.data())[i]; break;
                default: throw std::runtime_error("Unsupported quantized output: " + name);
            }
            result.f[i] = static_cast<float>((value + offset) * scale);
        }
        return result;
    }
};

Buffer& findBuffer(std::vector<Buffer>& buffers, const std::string& name) {
    for (auto& buffer : buffers) if (buffer.name == name) return buffer;
    throw std::runtime_error("Unknown tensor: " + name);
}

struct Graph {
    std::vector<Buffer> inputs, outputs;
    virtual ~Graph() = default;
    virtual void execute() = 0;
    void set(const std::string& name, const Tensor& tensor) { findBuffer(inputs, name).set(tensor); }
    void copyRaw(const std::string& destination, const std::string& source) {
        Buffer& target = findBuffer(inputs, destination);
        const Buffer& origin = findBuffer(outputs, source);
        target.setRaw(origin.raw(), target.bytes);
    }
    Tensor get(const std::string& name) const { return findBuffer(const_cast<std::vector<Buffer>&>(outputs), name).get(); }
    std::vector<std::string> inputNames() const {
        std::vector<std::string> result;
        for (auto& buffer : inputs) result.push_back(buffer.name);
        return result;
    }
    std::vector<int64_t> shape(const std::string& name) const {
        for (auto& buffer : inputs) if (buffer.name == name) return buffer.shape;
        throw std::runtime_error("Unknown input: " + name);
    }
};

Buffer::Type ortType(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return Buffer::Float;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return Buffer::I64;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return Buffer::I32;
        default: throw std::runtime_error("Unsupported ORT tensor type");
    }
}

struct CpuGraph : Graph {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "audio-bench"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> inputNames, outputNames;
    std::vector<Ort::Value> inputValues, outputValues;

    CpuGraph(const char* path, int threads) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        session = Ort::Session(env, path, options);
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session.GetInputCount(); ++i) {
            const auto info = session.GetInputTypeInfo(i);
            auto tensor = info.GetTensorTypeAndShapeInfo();
            inputs.emplace_back(session.GetInputNameAllocated(i, allocator).get(), tensor.GetShape(),
                                ortType(tensor.GetElementType()));
        }
        std::vector<std::string> names;
        for (size_t i = 0; i < session.GetOutputCount(); ++i)
            names.emplace_back(session.GetOutputNameAllocated(i, allocator).get());
        for (auto& name : names) outputNames.push_back(name.c_str());
        for (auto& b : inputs) {
            inputNames.push_back(b.name.c_str());
            inputValues.push_back(value(b));
        }
        auto probe = session.Run(Ort::RunOptions{nullptr}, inputNames.data(), inputValues.data(), inputs.size(),
                                 outputNames.data(), outputNames.size());
        for (size_t i = 0; i < probe.size(); ++i) {
            auto tensor = probe[i].GetTensorTypeAndShapeInfo();
            outputs.emplace_back(names[i], tensor.GetShape(), ortType(tensor.GetElementType()));
        }
        outputNames.clear();
        for (auto& b : outputs) {
            outputNames.push_back(b.name.c_str());
            outputValues.push_back(value(b));
        }
    }

    Ort::Value value(Buffer& b) {
        const auto type = b.type == Buffer::I64 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 :
                          b.type == Buffer::I32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 :
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        return Ort::Value::CreateTensor(memory, b.storage.data(), b.bytes, b.shape.data(), b.shape.size(), type);
    }

    void execute() override {
        session.Run(Ort::RunOptions{nullptr}, inputNames.data(), inputValues.data(), inputs.size(),
                    outputNames.data(), outputValues.data(), outputs.size());
    }
};

struct HtpGraph : Graph {
    void* library = nullptr;
    QNN_INTERFACE_VER_TYPE api{};
    QNN_SYSTEM_INTERFACE_VER_TYPE system{};
    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    QnnSystemContext_Handle_t metadata = nullptr;
    Qnn_ContextHandle_t context = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    std::vector<char> binary;
    std::vector<Qnn_Tensor_t> qInputs, qOutputs;

    void load(const char* path) {
        library = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
        if (!library) throw std::runtime_error(dlerror());
        auto providers = reinterpret_cast<decltype(&QnnInterface_getProviders)>(dlsym(library, "QnnInterface_getProviders"));
        if (!providers) throw std::runtime_error(dlerror());
        const QnnInterface_t** list = nullptr;
        uint32_t count = 0;
        check(providers(&list, &count), "Load QNN backend provider");
        if (count != 1 || list[0]->apiVersion.coreApiVersion.major != QNN_API_VERSION_MAJOR)
            throw std::runtime_error("Unexpected QNN backend provider ABI");
        api = list[0]->QNN_INTERFACE_VER_NAME;
        const QnnSystemInterface_t** systems = nullptr;
        check(QnnSystemInterface_getProviders(&systems, &count), "Load QNN system provider");
        if (count != 1 || systems[0]->systemApiVersion.major != QNN_SYSTEM_API_VERSION_MAJOR)
            throw std::runtime_error("Unexpected QNN system provider ABI");
        system = systems[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
        check(api.backendCreate(nullptr, nullptr, &backend), "Create QNN backend");
        check(api.deviceCreate(nullptr, nullptr, &device), "Create HTP device");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto size = file.tellg();
        if (size <= 0) throw std::runtime_error("Missing Context Binary");
        binary.resize(static_cast<size_t>(size));
        if (!file.seekg(0).read(binary.data(), size)) throw std::runtime_error("Read Context Binary failed");
        check(system.systemContextCreate(&metadata), "Create QNN metadata reader");
        const QnnSystemContext_BinaryInfo_t* info = nullptr;
        check(system.systemContextGetMetaData(metadata, binary.data(), binary.size(), &info), "Read Context metadata");
        check(api.contextCreateFromBinary(backend, device, nullptr, binary.data(), binary.size(), &context, nullptr),
              "Load HTP Context Binary");
        switch (info->version) {
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1: attach(info->contextBinaryInfoV1); break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2: attach(info->contextBinaryInfoV2); break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3: attach(info->contextBinaryInfoV3); break;
            default: throw std::runtime_error("Unsupported QNN binary metadata");
        }
    }

    template<typename B> void attach(const B& info) {
        if (info.numGraphs != 1) throw std::runtime_error("Expected one graph per Context Binary");
        const auto& g = info.graphs[0];
        switch (g.version) {
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1: bind(g.graphInfoV1); break;
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2: bind(g.graphInfoV2); break;
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3: bind(g.graphInfoV3); break;
            default: throw std::runtime_error("Unsupported QNN graph metadata");
        }
    }

    template<typename G> void bind(const G& info) {
        check(api.graphRetrieve(context, info.graphName, &graph), "Retrieve HTP graph");
        qInputs.assign(info.graphInputs, info.graphInputs + info.numGraphInputs);
        qOutputs.assign(info.graphOutputs, info.graphOutputs + info.numGraphOutputs);
        for (auto& t : qInputs) bindTensor(t, inputs);
        for (auto& t : qOutputs) bindTensor(t, outputs);
    }

    template<typename T> static void bindData(T& tensor, std::vector<Buffer>& buffers) {
        Buffer::Type type;
        switch (tensor.dataType) {
            case QNN_DATATYPE_FLOAT_32: type = Buffer::Float; break;
            case QNN_DATATYPE_FLOAT_16: type = Buffer::Half; break;
            case QNN_DATATYPE_UFIXED_POINT_8: type = Buffer::U8; break;
            case QNN_DATATYPE_UFIXED_POINT_16: type = Buffer::U16; break;
            case QNN_DATATYPE_SFIXED_POINT_8: type = Buffer::I8; break;
            case QNN_DATATYPE_SFIXED_POINT_16: type = Buffer::I16; break;
            case QNN_DATATYPE_UINT_32: type = Buffer::U32; break;
            case QNN_DATATYPE_INT_32: type = Buffer::I32; break;
            case QNN_DATATYPE_INT_64: type = Buffer::I64; break;
            default: throw std::runtime_error("Unsupported QNN dtype for " + std::string(tensor.name));
        }
        std::vector<int64_t> shape;
        for (uint32_t i = 0; i < tensor.rank; ++i) shape.push_back(tensor.dimensions[i]);
        auto& b = buffers.emplace_back(tensor.name, std::move(shape), type);
        if (!b.integer() && type != Buffer::Float && type != Buffer::Half) {
            if (tensor.quantizeParams.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET)
                throw std::runtime_error("Expected per-tensor QNN I/O encoding: " + b.name);
            b.scale = tensor.quantizeParams.scaleOffsetEncoding.scale;
            b.offset = tensor.quantizeParams.scaleOffsetEncoding.offset;
            if (!std::isfinite(b.scale) || b.scale <= 0) throw std::runtime_error("Invalid QNN scale: " + b.name);
        }
        tensor.memType = QNN_TENSORMEMTYPE_RAW;
        tensor.clientBuf = {b.storage.data(), static_cast<uint32_t>(b.bytes)};
    }

    static void bindTensor(Qnn_Tensor_t& tensor, std::vector<Buffer>& buffers) {
        switch (tensor.version) {
            case QNN_TENSOR_VERSION_1: bindData(tensor.v1, buffers); break;
            case QNN_TENSOR_VERSION_2: bindData(tensor.v2, buffers); break;
            default: throw std::runtime_error("Unsupported QNN tensor metadata");
        }
    }

    void execute() override {
        check(api.graphExecute(graph, qInputs.data(), qInputs.size(), qOutputs.data(), qOutputs.size(), nullptr, nullptr),
              "Execute HTP graph");
    }
    ~HtpGraph() override {
        if (context) api.contextFree(context, nullptr);
        if (metadata) system.systemContextFree(metadata);
        if (device) api.deviceFree(device);
        if (backend) api.backendFree(backend);
        if (library) dlclose(library);
    }
};

std::vector<float> readFloats(const std::string& path, size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Missing feature file: " + path);
    const auto size = file.tellg();
    if (size != static_cast<std::streamoff>(count * sizeof(float)))
        throw std::runtime_error("Unexpected feature size: " + path);
    std::vector<float> values(count);
    if (!file.seekg(0).read(reinterpret_cast<char*>(values.data()), size))
        throw std::runtime_error("Read feature failed: " + path);
    return values;
}

struct ManifestEntry {
    std::string file;
    std::string feature;
    double duration;
};

std::vector<ManifestEntry> readManifest(const std::string& path) {
    std::ifstream file(path);
    std::vector<ManifestEntry> result;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream stream(line);
        ManifestEntry entry;
        std::string duration;
        if (!std::getline(stream, entry.file, '\t') || !std::getline(stream, entry.feature, '\t') ||
            !std::getline(stream, duration, '\t'))
            throw std::runtime_error("Bad manifest line: " + line);
        entry.duration = std::stod(duration);
        result.push_back(entry);
    }
    return result;
}

Tensor tile(const Tensor& tensor, int batch) {
    Tensor result = tensor;
    result.shape[0] *= batch;
    for (int i = 1; i < batch; ++i) {
        result.f.insert(result.f.end(), tensor.f.begin(), tensor.f.end());
        result.i32.insert(result.i32.end(), tensor.i32.begin(), tensor.i32.end());
        result.i64.insert(result.i64.end(), tensor.i64.begin(), tensor.i64.end());
    }
    return result;
}

double logaddexp(double a, double b) {
    const double maximum = std::max(a, b);
    return maximum + std::log1p(std::exp(-std::abs(a - b)));
}

struct Hypothesis {
    double score = 0;
    std::vector<int> context;
    std::vector<double> probabilities;
    int blanks = 0;
};

struct TokenMap {
    std::map<std::string, int> tokens;
    int unknown = -1;
};

TokenMap readTokens(const std::string& path) {
    TokenMap result;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        const auto space = line.rfind(' ');
        if (space == std::string::npos) throw std::runtime_error("Bad token line: " + line);
        result.tokens[line.substr(0, space)] = std::stoi(line.substr(space + 1));
    }
    auto unknown = result.tokens.find("<unk>");
    if (unknown != result.tokens.end()) result.unknown = unknown->second;
    return result;
}

struct Keywords {
    std::map<std::vector<int>, std::string> labels;
    std::set<std::vector<int>> prefixes;
    int depth = 0;
};

Keywords readKeywords(const std::string& path, const TokenMap& tokens) {
    Keywords result;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        const auto at = line.find('@');
        const std::string phrase = line.substr(0, at);
        const std::string label = at == std::string::npos ? phrase : line.substr(at + 1);
        std::stringstream stream(phrase);
        std::vector<int> ids;
        std::string word;
        while (stream >> word) {
            auto found = tokens.tokens.find(word);
            if (found == tokens.tokens.end()) throw std::runtime_error("Unknown keyword token: " + word);
            ids.push_back(found->second);
        }
        if (ids.empty()) continue;
        result.labels[ids] = label;
        result.depth = std::max(result.depth, static_cast<int>(ids.size()));
        for (size_t length = 1; length <= ids.size(); ++length)
            result.prefixes.insert(std::vector<int>(ids.begin(), ids.begin() + length));
    }
    return result;
}

std::vector<int> lastTwo(const std::vector<int>& history) {
    if (history.size() <= 2) return history;
    return {history[history.size() - 2], history[history.size() - 1]};
}

double encoderUs = 0;
double decoderUs = 0;
double joinerUs = 0;

Tensor runDecoder(Graph& decoder, bool htp, const std::vector<int>& history) {
    Tensor y;
    y.shape = {1, static_cast<int64_t>(history.size())};
    if (htp) {
        y.type = Tensor::I32;
        for (int token : history) y.i32.push_back(token + 1);
    } else {
        y.type = Tensor::I64;
        y.i64.assign(history.begin(), history.end());
    }
    decoder.set("y", y);
    const auto start = Clock::now();
    decoder.execute();
    decoderUs += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    return decoder.get("decoder_out");
}

Tensor runJoiner(Graph& joiner, bool htp, const std::vector<Tensor>& encoders,
                 const std::vector<Tensor>& decoders) {
    if (!htp) {
        joiner.set("encoder_out", encoders[0]);
        joiner.set("decoder_out", decoders[0]);
        const auto start = Clock::now();
        joiner.execute();
        joinerUs += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        return joiner.get("logit");
    }
    const int batch = static_cast<int>(joiner.shape("encoder_out")[0]);
    Tensor encoder = tile(encoders[0], batch);
    Tensor decoder = decoders[0];
    decoder.shape[0] = batch;
    for (size_t i = 1; i < decoders.size(); ++i)
        decoder.f.insert(decoder.f.end(), decoders[i].f.begin(), decoders[i].f.end());
    for (size_t i = decoders.size(); i < static_cast<size_t>(batch); ++i)
        decoder.f.insert(decoder.f.end(), decoders.back().f.begin(), decoders.back().f.end());
    joiner.set("encoder_out", encoder);
    joiner.set("decoder_out", decoder);
    const auto start = Clock::now();
    joiner.execute();
    joinerUs += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    return joiner.get("logit");
}

std::vector<std::string> detect(Graph& encoder, Graph& decoder, Graph& joiner, bool htp, int batch,
                                const std::vector<float>& features, int frames,
                                const Keywords& keywords, int unknown, int beam = 4, double threshold = 0.25) {
    std::map<std::string, Tensor> states;
    std::vector<std::string> stateNames;
    int processed = 0;
    for (auto& buffer : encoder.inputs) {
        if (buffer.name == "x" || buffer.name == "processed_lens" ||
            buffer.name.rfind("keep_", 0) == 0 || buffer.name.rfind("bias_", 0) == 0) continue;
        stateNames.push_back(buffer.name);
        if (!htp) states[buffer.name] = Tensor::zeros(buffer.shape, Tensor::F32);
    }
    std::map<std::vector<int>, Tensor> projected;
    std::map<std::vector<int>, Hypothesis> active;
    const std::vector<int> initial = {-1, 0};
    active[initial] = Hypothesis{};
    std::vector<std::string> results;
    for (int offset = 0; offset + 45 <= frames; offset += 32) {
        Tensor x;
        x.type = Tensor::F32;
        x.shape = {1, 45, 80};
        x.f.assign(features.begin() + offset * 80, features.begin() + (offset + 45) * 80);
        encoder.set("x", x);
        if (!htp) {
            for (auto& [name, value] : states) encoder.set(name, value);
            Tensor processedLens;
            processedLens.type = Tensor::I64;
            processedLens.shape = {1};
            processedLens.i64 = {processed};
            encoder.set("processed_lens", processedLens);
        } else {
            for (int step : {1, 2, 4, 8}) {
                const int width = 80 / step;
                Tensor keep, bias;
                keep.type = bias.type = Tensor::F32;
                keep.shape = bias.shape = {1, 1, width};
                keep.f.resize(width);
                bias.f.resize(width);
                for (int index = 0; index < width; ++index) {
                    const int position = index * step;
                    const bool padded = position < 64 && processed <= 63 - position;
                    keep.f[index] = padded ? 0.0f : 1.0f;
                    bias.f[index] = padded ? -1000.0f : 0.0f;
                }
                encoder.set("keep_" + std::to_string(width), keep);
                encoder.set("bias_" + std::to_string(width), bias);
            }
        }
        const auto encoderStart = Clock::now();
        encoder.execute();
        encoderUs += std::chrono::duration<double, std::micro>(Clock::now() - encoderStart).count();
        if (htp) {
            // State encodings are identical on both sides; keep the U16 payload.
            for (auto& name : stateNames) encoder.copyRaw(name, "new_" + name);
            processed += 16;
        } else {
            for (auto& [name, value] : states) value = encoder.get("new_" + name);
            processed = static_cast<int>(encoder.get("new_processed_lens").i64[0]);
        }
        Tensor encoded = encoder.get("encoder_out");
        const int rows = static_cast<int>(encoded.shape[1]);
        const int width = static_cast<int>(encoded.shape[2]);
        for (int row = 0; row < rows; ++row) {
            Tensor frame;
            frame.type = Tensor::F32;
            frame.shape = {1, width};
            frame.f.assign(encoded.f.begin() + row * width, encoded.f.begin() + (row + 1) * width);
            std::vector<std::pair<std::vector<int>, Hypothesis>> items(active.begin(), active.end());
            std::vector<Tensor> decoderOutputs;
            for (auto& [history, hypothesis] : items) {
                auto input = lastTwo(history);
                auto found = projected.find(input);
                if (found == projected.end()) {
                    found = projected.emplace(input, runDecoder(decoder, htp, input)).first;
                }
                decoderOutputs.push_back(found->second);
            }
            struct Option {
                double score;
                std::vector<int> history;
                Hypothesis old;
                int token;
                double probability;
            };
            std::vector<Option> options;
            auto addOptions = [&](const std::vector<int>& history, const Hypothesis& hypothesis,
                                  const Tensor& logits) {
                double maximum = -std::numeric_limits<double>::infinity();
                for (float value : logits.f) maximum = std::max(maximum, static_cast<double>(value));
                double total = 0;
                for (float value : logits.f) total += std::exp(static_cast<double>(value) - maximum);
                std::vector<int> order(logits.f.size());
                for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return logits.f[a] > logits.f[b];
                });
                for (int index = 0; index < beam && index < static_cast<int>(order.size()); ++index) {
                    const int token = order[index];
                    const double logprob = static_cast<double>(logits.f[token]) - maximum - std::log(total);
                    options.push_back({hypothesis.score + logprob, history, hypothesis, token, std::exp(logprob)});
                }
            };
            if (!htp) {
                for (size_t i = 0; i < items.size(); ++i) {
                    joiner.set("encoder_out", frame);
                    joiner.set("decoder_out", decoderOutputs[i]);
                    const auto joinerStart = Clock::now();
                    joiner.execute();
                    joinerUs += std::chrono::duration<double, std::micro>(Clock::now() - joinerStart).count();
                    addOptions(items[i].first, items[i].second, joiner.get("logit"));
                }
            } else {
                for (size_t start = 0; start < items.size(); start += batch) {
                    const size_t size = std::min(static_cast<size_t>(batch), items.size() - start);
                    std::vector<Tensor> encoders(size, frame);
                    std::vector<Tensor> decoders;
                    for (size_t index = 0; index < size; ++index) decoders.push_back(decoderOutputs[start + index]);
                    Tensor logits = runJoiner(joiner, true, encoders, decoders);
                    for (size_t index = 0; index < size; ++index) {
                        Tensor rowLogits;
                        rowLogits.type = Tensor::F32;
                        rowLogits.shape = {1, logits.shape[1]};
                        rowLogits.f.assign(logits.f.begin() + index * logits.shape[1],
                                           logits.f.begin() + (index + 1) * logits.shape[1]);
                        addOptions(items[start + index].first, items[start + index].second, rowLogits);
                    }
                }
            }
            std::stable_sort(options.begin(), options.end(), [](const Option& a, const Option& b) {
                return a.score > b.score;
            });
            std::map<std::vector<int>, Hypothesis> next;
            for (size_t index = 0; index < options.size() && index < static_cast<size_t>(beam); ++index) {
                const Option& option = options[index];
                Hypothesis candidate;
                std::vector<int> history;
                if (option.token != 0 && option.token != unknown) {
                    std::vector<int> extended = option.old.context;
                    extended.push_back(option.token);
                    std::vector<int> context;
                    for (int length = std::min(static_cast<int>(extended.size()), keywords.depth); length > 0; --length) {
                        std::vector<int> suffix(extended.end() - length, extended.end());
                        if (keywords.prefixes.count(suffix)) { context = suffix; break; }
                    }
                    history = context.empty() ? initial : option.history;
                    if (!context.empty()) history.push_back(option.token);
                    candidate.score = option.score + static_cast<int>(context.size()) -
                                      static_cast<int>(option.old.context.size());
                    candidate.context = context;
                    if (!context.empty()) {
                        std::vector<double> probabilities = option.old.probabilities;
                        probabilities.push_back(option.probability);
                        const int keep = std::min(static_cast<int>(probabilities.size()), static_cast<int>(context.size()));
                        candidate.probabilities.assign(probabilities.end() - keep, probabilities.end());
                    }
                    candidate.blanks = 0;
                } else {
                    history = option.history;
                    candidate = option.old;
                    candidate.blanks += 1;
                }
                auto found = next.find(history);
                if (found == next.end()) {
                    next[history] = candidate;
                } else {
                    Hypothesis& previous = found->second;
                    const bool previousWins = previous.score >= candidate.score;
                    const Hypothesis& winner = previousWins ? previous : candidate;
                    Hypothesis merged = candidate;
                    merged.score = logaddexp(previous.score, candidate.score);
                    merged.context = winner.context;
                    merged.probabilities = winner.probabilities;
                    merged.blanks = winner.blanks;
                    found->second = merged;
                }
            }
            active = std::move(next);
            const Hypothesis* best = nullptr;
            for (auto& [history, hypothesis] : active)
                if (!best || hypothesis.score > best->score) best = &hypothesis;
            if (best && keywords.labels.count(best->context) && best->blanks >= 2 && !best->probabilities.empty()) {
                double mean = 0;
                for (double probability : best->probabilities) mean += probability;
                mean /= static_cast<double>(best->probabilities.size());
                if (mean >= threshold) {
                    results.push_back(keywords.labels.at(best->context));
                    active.clear();
                    active[initial] = Hypothesis{};
                }
            }
        }
    }
    return results;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("Expected smart_turn or zipformer");
        const std::string mode = argv[1];
        std::map<std::string, std::string> args;
        for (int i = 2; i + 1 < argc; i += 2) args[argv[i]] = argv[i + 1];
        auto required = [&](const std::string& key) {
            auto found = args.find(key);
            if (found == args.end()) throw std::runtime_error("Missing " + key);
            return found->second;
        };
        const int repeats = args.count("--repeats") ? std::stoi(args["--repeats"]) : 3;
        const auto manifest = readManifest(required("--manifest"));
        const std::string features = required("--features");
        FILE* output = std::fopen(required("--out").c_str(), "w");
        if (!output) throw std::runtime_error("Cannot write output");
        std::fprintf(output, "mode\tfile\trepeat\tbackend\tdevice_us\tgraph_us\tresult\n");
        if (mode == "smart_turn") {
            CpuGraph cpu(required("--cpu").c_str(), 1);
            HtpGraph htp;
            htp.load(required("--htp").c_str());
            CpuGraph* int8 = nullptr;
            if (args.count("--cpu-int8")) int8 = new CpuGraph(args["--cpu-int8"].c_str(), 1);
            auto tensors = [&]() {
                std::vector<std::pair<std::string, Graph*>> result{{"cpu", &cpu}, {"htp", &htp}};
                if (int8) result.emplace_back("cpu_int8", int8);
                return result;
            }();
            const auto first = readFloats(features + "/" + manifest[0].feature, 80 * 800);
            Tensor input;
            input.type = Tensor::F32;
            input.shape = {1, 80, 800};
            input.f = first;
            for (auto& [name, graph] : tensors) {
                graph->set("input_features", input);
                for (int i = 0; i < 2; ++i) graph->execute();
            }
            for (int repeat = 0; repeat < repeats; ++repeat) {
                for (auto& entry : manifest) {
                    Tensor feature;
                    feature.type = Tensor::F32;
                    feature.shape = {1, 80, 800};
                    feature.f = readFloats(features + "/" + entry.feature, 80 * 800);
                    for (auto& [name, graph] : tensors) {
                        graph->set("input_features", feature);
                        const auto start = Clock::now();
                        graph->execute();
                        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                        const Tensor logits = graph->get("logits");
                        std::fprintf(output, "smart_turn\t%s\t%d\t%s\t%.3f\t%.3f\t%.9g\n",
                                     entry.file.c_str(), repeat, name.c_str(), us, us, logits.f[0]);
                    }
                }
            }
            delete int8;
        } else if (mode == "zipformer") {
            const std::string work = required("--work");
            const std::string variant = args.count("--variant") ? args["--variant"] : "optimized";
            CpuGraph cpuEncoder((work + "/encoder/model.onnx").c_str(), 1);
            CpuGraph cpuDecoder((work + "/decoder/model.onnx").c_str(), 1);
            CpuGraph cpuJoiner((work + "/joiner/model.onnx").c_str(), 1);
            HtpGraph htpEncoder;
            HtpGraph htpDecoder;
            HtpGraph htpJoiner;
            htpEncoder.load((work + "/encoder/" + variant + "/context.bin").c_str());
            htpDecoder.load((work + "/decoder/" + variant + "/context.bin").c_str());
            htpJoiner.load((work + "/joiner/" + variant + "/context.bin").c_str());
            const TokenMap tokens = readTokens(required("--tokens"));
            const Keywords keywords = readKeywords(required("--keywords"), tokens);
            const int batch = static_cast<int>(htpJoiner.shape("encoder_out")[0]);
            auto firstFrames = [&]() {
                const auto size = std::ifstream(features + "/" + manifest[0].feature, std::ios::ate).tellg();
                return static_cast<int>(size / (80 * sizeof(float)));
            }();
            auto first = readFloats(features + "/" + manifest[0].feature, static_cast<size_t>(firstFrames) * 80);
            detect(cpuEncoder, cpuDecoder, cpuJoiner, false, 1, first, firstFrames, keywords, tokens.unknown);
            detect(htpEncoder, htpDecoder, htpJoiner, true, batch, first, firstFrames, keywords, tokens.unknown);
            for (int repeat = 0; repeat < repeats; ++repeat) {
                for (auto& entry : manifest) {
                    const auto size = std::ifstream(features + "/" + entry.feature, std::ios::ate).tellg();
                    const int frames = static_cast<int>(size / (80 * sizeof(float)));
                    auto values = readFloats(features + "/" + entry.feature, static_cast<size_t>(frames) * 80);
                    for (auto& [name, encoder, decoder, joiner, isHtp, joinerBatch] : {
                             std::tuple<std::string, Graph*, Graph*, Graph*, bool, int>{
                                 "cpu", &cpuEncoder, &cpuDecoder, &cpuJoiner, false, 1},
                             std::tuple<std::string, Graph*, Graph*, Graph*, bool, int>{
                                 "htp", &htpEncoder, &htpDecoder, &htpJoiner, true, batch}}) {
                        encoderUs = decoderUs = joinerUs = 0;
                        const auto start = Clock::now();
                        auto detections = detect(*encoder, *decoder, *joiner, isHtp, joinerBatch,
                                                 values, frames, keywords, tokens.unknown);
                        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                        std::string joined;
                        for (auto& detection : detections) {
                            if (!joined.empty()) joined += ";";
                            joined += detection;
                        }
                        std::fprintf(output, "zipformer\t%s\t%d\t%s\t%.3f\t%.3f\t%s\n",
                                     entry.file.c_str(), repeat, name.c_str(), us,
                                     encoderUs + decoderUs + joinerUs, joined.c_str());
                    }
                }
            }
        } else {
            throw std::runtime_error("Expected smart_turn or zipformer");
        }
        std::fclose(output);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}