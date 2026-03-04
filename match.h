// match.h
#pragma once
#include <vector>
#include <opencv2/opencv.hpp>

extern int    Row;
extern int    Col;
extern int    XCount;
extern bool   Match;
extern bool   MatchPrint;
extern int    YOffsetCorrection;
extern int    YOffsetMax;
extern bool AllowSecondRowRewriteFirstRow;
extern bool AllowFirstRowRewriteSecondRow;


extern double matchthreshold_XDir;
extern double matchthreshold_YDir;
extern double matchratioMinTre_XDir;
extern double matchratioMinTre_YDir;
extern double matchratioRatioThre_XDir;
extern double matchratioRatioThre_YDir;

extern int matchW_X_Dim, matchH_X_Dim;
extern int matchW_Y_Dim, matchH_Y_Dim;
extern int corrangeXDir_X, corrangeXDir_Y;
extern int corrangeYDir_X, corrangeYDir_Y;
extern int _imgWforMatchSave, _imgHforMatchSave;
extern int cutX, cutY, _cutmarginlim;

extern std::vector<int> AreaStartIndex, AreaEndIndex;
extern std::vector<double> CorX_X_Dim, CorY_X_Dim, CorX_Y_Dim, CorY_Y_Dim;
extern std::vector<double> MatchratioX, MatchratioMinX, MatchratioY, MatchratioMinY;
extern std::vector<double> CorXarray, CorYarray;
extern std::vector<double> LastCorArrayX, LastCorArrayY;
extern std::vector<int>    CorOk, CorCheckOk;
extern std::vector<double> SumX_XDim, SumY_XDim, SumX_YDim, SumY_YDim;

using MatchOpenCVRgbFn = void(__cdecl*)(
    unsigned char* sourcedata,
    unsigned char* templatedata,
    int source_imgW, int source_imgH,
    int template_imgW, int template_imgH,
    cv::Rect sourcerect,
    cv::Rect templaterect,
    double* matchrate,
    double* matchratioMinX,
    double matchratioMinTre_XDir,
    cv::Point* matchpoint 
    ,float& non_zero_rate, bool is_gray, bool is_dark, int bit_depth // ScientificResearchFluorescence.dll
    );

// 供其他 .cpp 使用的 extern 指针
extern MatchOpenCVRgbFn matchopencv_rgb;

void match(std::vector<cv::Mat> curlineImages,
    std::vector<cv::Mat> prelineImages,
    int nextlineidx);

void directSelect(std::vector<cv::Mat> curlineImages, std::vector<cv::Mat> prelineImages, int nextlineidx);

int selectFirst(std::vector<cv::Mat> curlineImages);

void match2Rows(std::vector<cv::Mat> curlineImages, std::vector<cv::Mat> prelineImages, int nextlineidx);

void select3Rows(int thirdlineidx);