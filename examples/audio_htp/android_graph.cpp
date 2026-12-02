// Resident batch-one graph runner for Android. The host supplies tensors over stdin.
#include <QnnInterface.h>
#include <System/QnnSystemInterface.h>
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void check(Qnn_ErrorHandle_t result, const char* action) {
    if (result != QNN_SUCCESS) throw std::runtime_error(std::string(action) + ": " + std::to_string(result));
}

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

    template<typename Native, typename Wire, typename Convert>
    void fromWire(FILE* input, Convert convert) {
        std::vector<Wire> values(count);
        if (fread(values.data(), sizeof(Wire), count, input) != count)
            throw std::runtime_error("Unexpected input EOF: " + name);
        std::transform(values.begin(), values.end(), reinterpret_cast<Native*>(storage.data()), convert);
    }

    template<typename Native, typename Wire, typename Convert>
    void toWire(FILE* output, Convert convert) const {
        const auto* data = reinterpret_cast<const Native*>(storage.data());
        std::vector<Wire> values(count);
        std::transform(data, data + count, values.begin(), convert);
        if (fwrite(values.data(), sizeof(Wire), count, output) != count) throw std::runtime_error("Output write failed");
    }

    template<typename T> void readQuantized(FILE* input) {
        fromWire<T, float>(input, [this](float v) {
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite input: " + name);
            return static_cast<T>(std::clamp(std::round(static_cast<double>(v) / scale) - offset,
                                           static_cast<double>(std::numeric_limits<T>::min()),
                                           static_cast<double>(std::numeric_limits<T>::max())));
        });
    }

    template<typename T> void writeQuantized(FILE* output) const {
        toWire<T, float>(output, [this](T v) { return (static_cast<int64_t>(v) + offset) * scale; });
    }

    void read(FILE* input) {
        switch (type) {
            case Float:
            case I64: if (fread(storage.data(), 1, bytes, input) != bytes) throw std::runtime_error("Unexpected EOF");
                      break;
            case Half: fromWire<_Float16, float>(input, [] (float v) { return v; }); break;
            case I32: fromWire<int32_t, int64_t>(input, [] (int64_t v) { return v; }); break;
            case U32: fromWire<uint32_t, int64_t>(input, [] (int64_t v) { return v; }); break;
            case U8: readQuantized<uint8_t>(input); break;
            case U16: readQuantized<uint16_t>(input); break;
            case I8: readQuantized<int8_t>(input); break;
            case I16: readQuantized<int16_t>(input); break;
        }
    }

    void write(FILE* output) const {
        switch (type) {
            case Float:
            case I64: if (fwrite(storage.data(), 1, bytes, output) != bytes) throw std::runtime_error("Write failed");
                      break;
            case Half: toWire<_Float16, float>(output, [] (_Float16 v) { return v; }); break;
            case I32: toWire<int32_t, int64_t>(output, [] (int32_t v) { return v; }); break;
            case U32: toWire<uint32_t, int64_t>(output, [] (uint32_t v) { return v; }); break;
            case U8: writeQuantized<uint8_t>(output); break;
            case U16: writeQuantized<uint16_t>(output); break;
            case I8: writeQuantized<int8_t>(output); break;
            case I16: writeQuantized<int16_t>(output); break;
        }
    }
};

struct Graph {
    std::vector<Buffer> inputs, outputs;
    virtual ~Graph() = default;
    virtual void execute() = 0;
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
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "audio-htp"};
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

void describe(FILE* stream, const std::vector<Buffer>& buffers) {
    fprintf(stream, "%zu\n", buffers.size());
    for (auto& tensor : buffers) {
        fprintf(stream, "%s %c", tensor.name.c_str(), tensor.integer() ? 'i' : 'f');
        for (int64_t dim : tensor.shape) fprintf(stream, " %lld", static_cast<long long>(dim));
        fprintf(stream, "\n");
    }
}

void serve(Graph& graph, FILE* stream) {
    describe(stream, graph.inputs);
    describe(stream, graph.outputs);
    fflush(stream);
    for (int command; (command = getchar()) != EOF;) {
        if (command != 1) throw std::runtime_error("Invalid graph request");
        for (auto& input : graph.inputs) input.read(stdin);
        auto start = Clock::now();
        graph.execute();
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (fwrite(&us, sizeof(us), 1, stream) != 1) throw std::runtime_error("Timing write failed");
        for (auto& output : graph.outputs) output.write(stream);
        fflush(stream);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) return 2;
    // Keep backend diagnostics out of the binary stdout stream.
    FILE* stream = fdopen(dup(STDOUT_FILENO), "wb");
    if (!stream || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 2;
    try {
        std::string backend = argv[1];
        if (backend == "cpu") {
            CpuGraph graph(argv[2], argc == 4 ? std::stoi(argv[3]) : 1);
            serve(graph, stream);
        } else if (backend == "htp") {
            HtpGraph graph;
            graph.load(argv[2]);
            serve(graph, stream);
        } else {
            throw std::runtime_error("Expected cpu or htp");
        }
        fclose(stream);
    } catch (const std::exception& err) {
        fprintf(stderr, "%s\n", err.what());
        fclose(stream);
        return 1;
    }
}
