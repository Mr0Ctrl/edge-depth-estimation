#include "spatial/depth_engine.hpp"
#include "spatial/logger.hpp"

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <vector>

namespace spatial
{
    struct DepthEngine::Impl
    {
        cv::dnn::Net net;
        cv::Mat blob;
        cv::Mat rawOutput;

        cv::Mat vis8U;
        cv::Mat linear2D;
        cv::Mat prevDepth2D;
        std::vector<float> sortScratch;
        bool hasTemporalBounds = false;
        float emaLow = 0.0f;
        float emaHigh = 1.0f;
    };

    DepthEngine::DepthEngine() : m_isLoaded(false), m_inputWidth(256), m_inputHeight(256), m_impl(std::make_unique<Impl>()) {}

    DepthEngine::~DepthEngine() = default;

    void DepthEngine::resetTemporalState()
    {
        m_impl->hasTemporalBounds = false;
        m_impl->prevDepth2D.release();
    }

    cv::Mat DepthEngine::linearizeDisparity(const cv::Mat &rawDisparity)
    {
        if (rawDisparity.empty())
            return cv::Mat();

        cv::Mat continuous = rawDisparity.isContinuous() ? rawDisparity : rawDisparity.clone();
        if (continuous.type() != CV_32F)
        {
            continuous.convertTo(continuous, CV_32F);
        }

        const size_t n = continuous.total();
        if (n < 2)
        {
            return cv::Mat::zeros(continuous.size(), CV_32F);
        }

        const float *ptr = continuous.ptr<float>();
        m_impl->sortScratch.assign(ptr, ptr + n);

        const float lowP = std::clamp(m_config.lowPercentile, 0.0f, 0.99f);
        const float highP = std::clamp(m_config.highPercentile, lowP + 1e-4f, 1.0f);

        size_t lowIdx = static_cast<size_t>(lowP * (n - 1));
        size_t highIdx = std::max(lowIdx + 1, static_cast<size_t>(highP * (n - 1)));
        highIdx = std::min(highIdx, n - 1);

        std::nth_element(m_impl->sortScratch.begin(),
                         m_impl->sortScratch.begin() + lowIdx,
                         m_impl->sortScratch.end());
        float pLow = m_impl->sortScratch[lowIdx];

        std::nth_element(m_impl->sortScratch.begin() + lowIdx + 1,
                         m_impl->sortScratch.begin() + highIdx,
                         m_impl->sortScratch.end());
        float pHigh = m_impl->sortScratch[highIdx];

        if (!m_impl->hasTemporalBounds || (m_config.emaAlpha >= 1.0f))
        {
            m_impl->emaLow = pLow;
            m_impl->emaHigh = pHigh;
            m_impl->hasTemporalBounds = true;
        }
        else
        {
            const float alpha = std::clamp(m_config.emaAlpha, 0.01f, 1.0f);
            m_impl->emaLow = pLow * alpha + (1 - alpha) * m_impl->emaLow;
            m_impl->emaHigh = pHigh * alpha + (1 - alpha) * m_impl->emaHigh;
        }

        const float span = m_impl->emaHigh - m_impl->emaLow;

        if (span < 1e-6f)
        {
            return cv::Mat::zeros(continuous.size(), CV_32F);
        }

        continuous.convertTo(m_impl->linear2D, CV_32F, 1.0 / span, -m_impl->emaLow / span);
        cv::max(m_impl->linear2D, 0.0f, m_impl->linear2D);
        cv::min(m_impl->linear2D, 1.0f, m_impl->linear2D);

        if (m_config.linearize)
        {
            cv::max(m_impl->linear2D, m_config.skyFloor, m_impl->linear2D);
            cv::divide(1.0f, m_impl->linear2D, m_impl->linear2D);

            const float denom = std::max(m_config.zFar - m_config.zNear, 1e-6f);
            m_impl->linear2D.convertTo(m_impl->linear2D, CV_32F, 1.0 / denom, -m_config.zNear / denom);
            cv::max(m_impl->linear2D, 0.0f, m_impl->linear2D);
            cv::min(m_impl->linear2D, 1.0f, m_impl->linear2D);

            if (m_config.invertNearBright)
            {
                m_impl->linear2D = 1.0f - m_impl->linear2D;
            }
        }

        if (m_config.emaAlpha < 1.0f)
        {
            const float alpha = std::clamp(m_config.emaAlpha, 0.01f, 1.0f);
            if (!m_impl->prevDepth2D.empty() && m_impl->prevDepth2D.size() == m_impl->linear2D.size())
            {
                cv::addWeighted(m_impl->linear2D, alpha, m_impl->prevDepth2D, 1.0 - alpha, 0.0, m_impl->linear2D);
            }
            m_impl->linear2D.copyTo(m_impl->prevDepth2D);
        }

        return m_impl->linear2D;
    }

    bool DepthEngine::loadModel(const std::string &modelPath, bool useGPU)
    {
        m_isLoaded = false;
        try
        {
            m_impl->net = cv::dnn::readNetFromONNX(modelPath);
        }
        catch (const cv::Exception &e)
        {
            SPATIAL_LOG_ERROR(e.what());
            return false;
        }
        if (m_impl->net.empty())
        {
            SPATIAL_LOG_ERROR("Model empty");
            return false;
        }

        if (useGPU)
        {
            if (cv::cuda::getCudaEnabledDeviceCount())
            {
                m_impl->net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
                m_impl->net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
                SPATIAL_LOG_INFO("CUDA backend selected");
            }
            else
            {
                m_impl->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
                m_impl->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
                SPATIAL_LOG_WARN("CPU backend fallback");
            }
        }
        else
        {
            m_impl->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            m_impl->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            SPATIAL_LOG_INFO("CPU backend selected");
        }

        m_isLoaded = true;
        return true;
    }

    bool DepthEngine::estimate(const cv::Mat &frame, cv::Mat &depthMap, cv::Mat *coloredDepth)
    {
        if (!m_isLoaded || frame.empty())
            return false;

        cv::dnn::blobFromImage(frame, m_impl->blob, 1.0 / 255.0, cv::Size(m_inputWidth, m_inputHeight), cv::Scalar(123.675, 116.28, 103.53), true, false);

        // model run
        m_impl->net.setInput(m_impl->blob);
        m_impl->rawOutput = m_impl->net.forward();

        if (!(m_impl->rawOutput.total() == static_cast<size_t>(m_inputWidth * m_inputHeight)))
        {
            SPATIAL_LOG_ERROR("rawOutput dimension miss match");
            return false;
        }

        cv::Mat disparity2D(m_inputHeight, m_inputWidth, CV_32F, m_impl->rawOutput.ptr<float>());
        m_impl->linear2D = linearizeDisparity(disparity2D);
        cv::resize(m_impl->linear2D, depthMap, frame.size(), 0, 0, cv::INTER_LINEAR);

        if (coloredDepth != nullptr)
        {
            depthMap.convertTo(m_impl->vis8U, CV_8U, 255.0);
            cv::applyColorMap(m_impl->vis8U, *coloredDepth, cv::COLORMAP_INFERNO);
        }

        return true;
    }
} // namespace spatial
