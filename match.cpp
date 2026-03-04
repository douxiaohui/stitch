#pragma once
#include "match.h"
#include <cstdint>
#include <windows.h>
#include <atomic>
#include <vector>
#include <string>
#include <algorithm>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <wtypes.h>
#include <opencv2/opencv.hpp>
using namespace std;
using namespace cv;

int Row = 1;//一行的图像数量
int Col = 1;//一行的图像数量
int XCount = 1;//一行的图像数量
bool Match = true; // 是否启用匹配逻辑
bool MatchPrint = true; 
int YOffsetCorrection = 1; // Y 方向偏移校正。
int YOffsetMax = 0; // 固定y偏移量
// 阈值
double matchthreshold_XDir = 0.15;
double matchthreshold_YDir = 0.1;
double matchratioMinTre_XDir = 0.15;
double matchratioMinTre_YDir = 0.15;//0.15
double matchratioRatioThre_XDir = 0.25;
double matchratioRatioThre_YDir = 0.25;
// ROI 尺寸与搜索扩展
int matchW_X_Dim = 140, matchH_X_Dim = 1600;
int matchW_Y_Dim = 2000, matchH_Y_Dim = 140;
int corrangeXDir_X = 24, corrangeXDir_Y = 56;
int corrangeYDir_X = 32, corrangeYDir_Y = 56;//32，56
int _imgWforMatchSave = 1958, _imgHforMatchSave = 2326;

int cutX = 192, cutY = 192, _cutmarginlim = 0; // 安全边距

int matchdevide = 1;
vector<int> AreaStartIndex; // 要处理的起始位置
vector<int> AreaEndIndex;
vector<double> CorX_X_Dim;
vector<double> CorY_X_Dim;
vector<double> CorX_Y_Dim;
vector<double> CorY_Y_Dim;
vector<double> MatchratioX;
vector<double> MatchratioMinX;
vector<double> MatchratioY;
vector<double> MatchratioMinY;
vector<double> CorXarray; // 当前图在 X 方向最终需要平移多少
vector<double> CorYarray; // 当前图在 Y 方向最终需要平移多少
vector<double> SumX_XDim; // 本行“X 向匹配（X_Dim）得到的 X 分量（CorX_…）”的累计和。
vector<double> SumY_XDim; // 本行“X 向匹配（X_Dim）得到的 Y 分量（CorY_…）”的累计和。
vector<double> SumX_YDim; // 本行“Y 向匹配（Y_Dim）得到的 X 分量”的累计和。
vector<double> SumY_YDim; // 本行“Y 向匹配（Y_Dim）得到的 Y 分量”的累计和。
vector<double> LastCorArrayX; // CorXarray 限幅后用于实际拼贴的值
vector<double> LastCorArrayY; // CorYarray 限幅后用于实际拼贴的值
vector<int> CorOk; // 匹配是否有效
vector<int> CorCheckOk; // 流程是否跑完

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


// 1) 显式加载 DLL
HMODULE hDll = LoadLibraryA("E:/Microsoft Visual Studio/dll/ScientificResearchFluorescence.dll");//cudaopencv

// 2) 查找导出函数地址
MatchOpenCVRgbFn matchopencv_rgb = reinterpret_cast<MatchOpenCVRgbFn>(
    GetProcAddress(hDll, "matchopencv_rgb")
    );


//void match(byte* curlinebgrpointer, byte* prelinebgrpointer, int nextlineidx) // nextlineidx：当前是第几行
void match(vector<Mat> curlineImages, vector<Mat> prelineImages, int nextlineidx) // nextlineidx：当前是第几行
{
    _imgWforMatchSave = curlineImages[0].cols;
    _imgHforMatchSave = curlineImages[0].rows;

    for (int i = AreaStartIndex[nextlineidx]; i < AreaEndIndex[nextlineidx] + 1; i++)
    {
        
        bool enableYmatch = false;
        bool enableXmatch = false;
        int lastprocesscount = i + nextlineidx * XCount;
        int sourceY = 0;
        int templateY = 0;
        if (lastprocesscount == 2027)
        {
            cout << "161";
        }
        if (lastprocesscount % XCount != 0 && Match)
        {
            enableXmatch = true;
        }
        else
        {
            enableXmatch = false;
        }
        if (lastprocesscount / XCount != 0 && Match)
        {
            enableYmatch = true;
            /*if (YOffsetCorrection == 1)
            {
                if (nextlineidx > 0)//sourceY往下加的数据
                    sourceY = (int)(StmCom.stmYD[i + (nextlineidx - 1) * SlideXCount] / SlideIncreY);
                templateY = (int)(StmCom.stmYD[i + nextlineidx * SlideXCount] / SlideIncreY);
            }
            Interlocked.Add(ref _yMatchTarget, 1);*/
        }
        else
        {
            enableYmatch = false;
        }        
        if (enableXmatch)
        {
            for (int m = 0; m < matchdevide; m++)
            {
                cv::Point minpoint(0, 0);
                cv::Rect sourceRec(
                    _imgWforMatchSave - cutX - matchW_X_Dim / 2 - corrangeXDir_X,
                    (_imgHforMatchSave - matchH_X_Dim) / 2 - corrangeXDir_Y + m * (matchH_X_Dim / matchdevide),
                    matchW_X_Dim + corrangeXDir_X * 2,
                    matchH_X_Dim / matchdevide + corrangeXDir_Y * 2
                );

                cv::Rect templateRecI(
                    cutX - matchW_X_Dim / 2,
                    (_imgHforMatchSave - matchH_X_Dim) / 2 + m * (matchH_X_Dim / matchdevide),
                    matchW_X_Dim,
                    matchH_X_Dim / matchdevide
                );
                Mat a = curlineImages[i - 1](sourceRec);
                Mat b = curlineImages[i](templateRecI);
                Mat c = curlineImages[i - 1];
                Mat d = curlineImages[i];
                
                
                float non_zero_rate = 0.0;
                int bit_depth = 12;
                double matchratioXTemp = 0, matchratioMinXTemp = 0;
                /*Mat image_source_rgb, image_template_rgb;
                double alpha = 255.0 / ((bit_depth == 12) ? 4095.0 : 65535.0);
                curlineImages[i - 1].convertTo(image_source_rgb, CV_8U, alpha);
                curlineImages[i].convertTo(image_template_rgb, CV_8U, alpha);*/
                matchopencv_rgb(
                    curlineImages[i - 1].data,
                    curlineImages[i].data,
                    _imgWforMatchSave, _imgHforMatchSave,
                    _imgWforMatchSave, _imgHforMatchSave,
                    sourceRec, templateRecI,
                    &matchratioXTemp, &matchratioMinXTemp, matchratioMinTre_XDir, &minpoint
                     , non_zero_rate, false, false, 8
                    // ,non_zero_rate, true, false, bit_depth // ScientificResearchFluorescence.dll
                );
                MatchratioX[lastprocesscount] = matchratioXTemp;
                MatchratioMinX[lastprocesscount] = matchratioMinXTemp;
                
                CorX_X_Dim[lastprocesscount] = minpoint.x - corrangeXDir_X;
                CorY_X_Dim[lastprocesscount] = minpoint.y - corrangeXDir_Y;
                cout << "X:" << lastprocesscount << " CorX_X_Dim[lastprocesscount]: " << CorX_X_Dim[lastprocesscount] << " CorY_Y_Dim[lastprocesscount]: " << CorY_X_Dim[lastprocesscount] << endl;
                if (MatchratioX[lastprocesscount] <= matchthreshold_XDir && MatchratioMinX[lastprocesscount] <= matchratioRatioThre_XDir &&
                    MatchratioMinX[lastprocesscount] != 0 && MatchratioX[lastprocesscount] != 0)
                    break;
            }
        }
        if (enableYmatch)
        {
            if (YOffsetCorrection == 1)
            {
                int maxY = _imgHforMatchSave - (_imgHforMatchSave - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y + matchH_Y_Dim + corrangeYDir_Y * 2);
                if (YOffsetMax > 0)
                    maxY = YOffsetMax;
                if (sourceY > maxY)
                {
                    sourceY = maxY;
                }
                if (sourceY < -maxY)
                {
                    sourceY = maxY;
                }
                if (templateY > maxY)
                {
                    templateY = maxY;
                }
                if (templateY < -maxY)
                {
                    templateY = maxY;
                }
            }
            for (int m = 0; m < matchdevide; m++)
            {
                cv::Point minpoint(0, 0);

                cv::Rect sourceRec(
                    (_imgWforMatchSave - matchW_Y_Dim) / 2 - corrangeYDir_X + m * (matchW_Y_Dim / matchdevide),
                    _imgHforMatchSave - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y + sourceY,
                    matchW_Y_Dim / matchdevide + corrangeYDir_X * 2,
                    matchH_Y_Dim + corrangeYDir_Y * 2);

                cv::Rect templateRecI(
                    (_imgWforMatchSave - matchW_Y_Dim) / 2 + m * (matchW_Y_Dim / matchdevide),
                    cutY - matchH_Y_Dim / 2 + templateY,
                    matchW_Y_Dim / matchdevide,
                    matchH_Y_Dim);

                Mat e = prelineImages[i](sourceRec);
                Mat f = curlineImages[i](templateRecI);
                
                double matchratioYTemp = 0, matchratioMinYTemp = 0;

                float non_zero_rate = 0.0;
                int bit_depth = 12;
                matchopencv_rgb(
                    prelineImages[i].data,
                    curlineImages[i].data,
                    _imgWforMatchSave, _imgHforMatchSave,
                    _imgWforMatchSave, _imgHforMatchSave,
                    sourceRec, templateRecI,
                    &matchratioYTemp, &matchratioMinYTemp, matchratioMinTre_YDir, &minpoint
                     , non_zero_rate, false, false, 8
                    // ,non_zero_rate, true, false, bit_depth // ScientificResearchFluorescence.dll
                );
                MatchratioY[lastprocesscount] = matchratioYTemp;
                MatchratioMinY[lastprocesscount] = matchratioMinYTemp;

                CorX_Y_Dim[lastprocesscount] = minpoint.x - corrangeYDir_X;
                CorY_Y_Dim[lastprocesscount] = minpoint.y - corrangeYDir_Y;
                cout << "Y:" << lastprocesscount << " CorX_Y_Dim[lastprocesscount]: " << CorX_Y_Dim[lastprocesscount] << " CorY_Y_Dim[lastprocesscount]: " << CorY_Y_Dim[lastprocesscount] << endl;
                if (MatchratioY[lastprocesscount] <= matchthreshold_YDir && MatchratioMinY[lastprocesscount] <= matchratioRatioThre_YDir &&
                    MatchratioMinY[lastprocesscount] != 0 && MatchratioY[lastprocesscount] != 0)
                    break;
            }
        }
    };

    for (int i = AreaStartIndex[nextlineidx]; i < AreaEndIndex[nextlineidx] + 1; i++)
    {
        bool enableYmatch = false;//Y是否需要处理
        bool enableXmatch = false;//X是否需要处理
        bool matchX_OK = false;//X拼接成功？
        bool matchY_OK = false;//Y拼接成功？
        int corX_XY_Dim = 0;
        int corY_XY_Dim = 0;
        int lastprocesscount = i + nextlineidx * XCount;

        if (lastprocesscount == 34)
        {
            Mat aa = curlineImages[i];
            Mat a1 = curlineImages[i];
        }

        if (lastprocesscount % XCount != 0 && Match)
        {
            enableXmatch = true;
        }
        else
        {
            enableXmatch = false;
        }

        if (lastprocesscount / XCount != 0 && Match)
        {
            enableYmatch = true;
        }
        else
        {
            enableYmatch = false;
        }

        if (enableXmatch)
        {
            if (MatchratioX[lastprocesscount] > matchthreshold_XDir || MatchratioX[lastprocesscount] == 0
                || MatchratioMinX[lastprocesscount] > matchratioRatioThre_XDir || MatchratioMinX[lastprocesscount] == 0)
            {
                CorX_X_Dim[lastprocesscount] = 0;
                CorY_X_Dim[lastprocesscount] = 0;
                matchX_OK = false;
            }
            else
            {
                CorOk[lastprocesscount] = 1;
                cout << "CorOk[" << lastprocesscount << "] = 1" << endl;
                matchX_OK = true;
            }
        }

        if (MatchratioY[lastprocesscount] > matchthreshold_YDir || MatchratioY[lastprocesscount] == 0
            || MatchratioMinY[lastprocesscount] > matchratioRatioThre_YDir || MatchratioMinY[lastprocesscount] == 0)
        {
            CorX_Y_Dim[lastprocesscount] = 0;
            CorY_Y_Dim[lastprocesscount] = 0;
            matchY_OK = false;
        }
        else
        {
            CorOk[lastprocesscount] = 1;
            cout << "CorOk[" << lastprocesscount << "] = 1" << endl;
            matchY_OK = true;
        }
           
        bool nextOK = true;
        if (MatchratioY[lastprocesscount + 1] > matchthreshold_YDir || MatchratioY[lastprocesscount + 1] == 0
            || MatchratioMinY[lastprocesscount + 1] > matchratioRatioThre_YDir || MatchratioMinY[lastprocesscount + 1] == 0
            || MatchratioX[lastprocesscount + 1] > matchthreshold_XDir || MatchratioX[lastprocesscount + 1] == 0
            || MatchratioMinX[lastprocesscount + 1] > matchratioRatioThre_XDir || MatchratioMinX[lastprocesscount + 1] == 0)
        {
            nextOK = false;
        }

        int midYcount = lastprocesscount - XCount;
        if (enableXmatch && enableYmatch)
        {
            if (matchX_OK && matchY_OK)
            {
                if (CorOk[lastprocesscount - 1] == 1 && CorOk[lastprocesscount - XCount] == 1)
                {
                    corX_XY_Dim = CorX_X_Dim[lastprocesscount] + CorX_Y_Dim[lastprocesscount];
                    corY_XY_Dim = CorY_X_Dim[lastprocesscount] + CorY_Y_Dim[lastprocesscount];
                    CorXarray[lastprocesscount] = (corX_XY_Dim + CorXarray[lastprocesscount - 1] + CorXarray[midYcount]) / 2;
                    CorYarray[lastprocesscount] = (corY_XY_Dim + CorYarray[lastprocesscount - 1] + CorYarray[midYcount]) / 2;
                    cout << lastprocesscount << "都找到了" << endl;
                    cout << "CorXarray[" << lastprocesscount << "]= 左边的 " << CorXarray[lastprocesscount - 1] << " + 上面的 " << CorXarray[midYcount] << " /2 " << endl;
                    cout << "CorYarray[" << lastprocesscount << "]= 左边的 " << CorYarray[lastprocesscount - 1] << " + 上面的 " << CorYarray[midYcount] << " /2 " << endl;

                }
                else if (CorOk[lastprocesscount - 1] == 1 && CorOk[lastprocesscount - XCount] != 1)
                {
                    corX_XY_Dim = CorX_X_Dim[lastprocesscount];
                    corY_XY_Dim = CorY_X_Dim[lastprocesscount];
                    CorXarray[lastprocesscount] = (corX_XY_Dim + CorXarray[lastprocesscount - 1]);
                    CorYarray[lastprocesscount] = (corY_XY_Dim + CorYarray[lastprocesscount - 1]);

                    CorOk[lastprocesscount - XCount] = 1; ///////////////////////////////// 重设临近偏移量
                    CorXarray[lastprocesscount - XCount] = -CorX_Y_Dim[lastprocesscount] + CorXarray[lastprocesscount];/////////////////////////////
                    CorYarray[lastprocesscount - XCount] = -CorY_Y_Dim[lastprocesscount] + CorYarray[lastprocesscount];////////////////////////////
                    cout << lastprocesscount - XCount << "被下一行修正" << endl;
                    cout << "CorXarray[" << lastprocesscount - XCount << "]=-CorX_Y_Dim[" << lastprocesscount << "]+CorXarray[" << lastprocesscount << "]=" << CorX_Y_Dim[lastprocesscount] << "+" << CorXarray[lastprocesscount] << endl;
                    cout << "CorYarray[" << lastprocesscount - XCount << "]=-CorY_Y_Dim[" << lastprocesscount << "]+CorYarray[" << lastprocesscount << "]=" << CorY_Y_Dim[lastprocesscount] << "+" << CorYarray[lastprocesscount] << endl;
                }
                else if (CorOk[lastprocesscount - 1] != 1 && CorOk[lastprocesscount - XCount] == 1)
                {
                    corX_XY_Dim = CorX_Y_Dim[lastprocesscount];
                    corY_XY_Dim = CorY_Y_Dim[lastprocesscount];
                    CorXarray[lastprocesscount] = (corX_XY_Dim + CorXarray[midYcount]);
                    CorYarray[lastprocesscount] = (corY_XY_Dim + CorYarray[midYcount]);

                    CorOk[lastprocesscount - 1] = 1; ///////////////////////////////// 重设临近偏移量
                    CorXarray[lastprocesscount - 1] = -CorX_X_Dim[lastprocesscount] + CorXarray[lastprocesscount];/////////////////////////////
                    CorYarray[lastprocesscount - 1] = -CorY_X_Dim[lastprocesscount] + CorYarray[lastprocesscount];////////////////////////////
                    cout << lastprocesscount - 1 << "被下一张修正" << endl;
                    cout << "CorXarray[" << lastprocesscount - 1 << "]=-CorX_X_Dim[" << lastprocesscount << "]+CorXarray[" << lastprocesscount << "]=" << CorX_X_Dim[lastprocesscount] << "+" << CorXarray[lastprocesscount] << endl;
                    cout << "CorYarray[" << lastprocesscount - 1 << "]=-CorY_X_Dim[" << lastprocesscount << "]+CorYarray[" << lastprocesscount << "]=" << CorY_X_Dim[lastprocesscount] << "+" << CorYarray[lastprocesscount] << endl;
                }
                else
                {
                    if ((i != AreaEndIndex[nextlineidx]) && (!nextOK))
                    {
                        corX_XY_Dim = CorX_X_Dim[lastprocesscount] + CorX_Y_Dim[lastprocesscount];
                        corY_XY_Dim = CorY_X_Dim[lastprocesscount] + CorY_Y_Dim[lastprocesscount];
                        CorXarray[lastprocesscount] = (corX_XY_Dim + CorXarray[lastprocesscount - 1] + CorXarray[midYcount]) / 2;
                        CorYarray[lastprocesscount] = (corY_XY_Dim + CorYarray[lastprocesscount - 1] + CorYarray[midYcount]) / 2;

                        CorOk[lastprocesscount - XCount] = 1; ///////////////////////////////// 重设临近偏移量
                        CorOk[lastprocesscount - 1] = 1; ///////////////////////////////// 重设临近偏移量
                        CorXarray[lastprocesscount - XCount] = -CorX_Y_Dim[lastprocesscount] + CorXarray[lastprocesscount];/////////////////////////////
                        CorYarray[lastprocesscount - XCount] = -CorY_Y_Dim[lastprocesscount] + CorYarray[lastprocesscount];////////////////////////////
                        CorXarray[lastprocesscount - 1] = -CorX_X_Dim[lastprocesscount] + CorXarray[lastprocesscount];/////////////////////////////
                        CorYarray[lastprocesscount - 1] = -CorY_X_Dim[lastprocesscount] + CorYarray[lastprocesscount];////////////////////////////
                        cout << lastprocesscount - XCount << "被下一行修正" << lastprocesscount - 1 << "被下一张修正" << endl;
                        cout << "CorXarray[" << lastprocesscount - XCount << "]=-CorX_Y_Dim[" << lastprocesscount << "]+CorXarray[" << lastprocesscount << "]=" << CorX_Y_Dim[lastprocesscount] << "+" << CorXarray[lastprocesscount] << endl;
                        cout << "CorYarray[" << lastprocesscount - XCount << "]=-CorY_Y_Dim[" << lastprocesscount << "]+CorYarray[" << lastprocesscount << "]=" << CorY_Y_Dim[lastprocesscount] << "+" << CorYarray[lastprocesscount] << endl;
                        cout << "CorXarray[" << lastprocesscount - 1 << "]=-CorX_X_Dim[" << lastprocesscount << "]+CorXarray[" << lastprocesscount << "]=" << CorX_X_Dim[lastprocesscount] << "+" << CorXarray[lastprocesscount] << endl;
                        cout << "CorYarray[" << lastprocesscount - 1 << "]=-CorY_X_Dim[" << lastprocesscount << "]+CorYarray[" << lastprocesscount << "]=" << CorY_X_Dim[lastprocesscount] << "+" << CorYarray[lastprocesscount] << endl;
                    }
                    else
                    {
                        //CorOk[lastprocesscount] = 0;
                        corX_XY_Dim = CorX_X_Dim[lastprocesscount] + CorX_Y_Dim[lastprocesscount];
                        corY_XY_Dim = CorY_X_Dim[lastprocesscount] + CorY_Y_Dim[lastprocesscount];
                        CorXarray[lastprocesscount] = (corX_XY_Dim + CorXarray[lastprocesscount - 1] + CorXarray[midYcount]) / 2;
                        CorYarray[lastprocesscount] = (corY_XY_Dim + CorYarray[lastprocesscount - 1] + CorYarray[midYcount]) / 2;
                    }
                }
                if (CorXarray[lastprocesscount - XCount] > cutX - _cutmarginlim || CorXarray[lastprocesscount] < -cutX + _cutmarginlim)
                {
                    if (CorXarray[lastprocesscount - XCount] > cutX - _cutmarginlim)
                        CorXarray[lastprocesscount - XCount] = cutX - _cutmarginlim;
                    if (CorXarray[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                        CorXarray[lastprocesscount - XCount] = -cutX + _cutmarginlim;
                }
            }
            else if (matchX_OK && !matchY_OK)
            {
                if ((i != AreaEndIndex[nextlineidx]) && nextOK && (CorOk[lastprocesscount - 1] != 1))
                {
                    CorOk[lastprocesscount] = 0;
                }
                corX_XY_Dim = CorX_X_Dim[lastprocesscount];
                corY_XY_Dim = CorY_X_Dim[lastprocesscount];
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[lastprocesscount - 1];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[lastprocesscount - 1];
                cout << lastprocesscount << "y方向未找到被x修正" << endl;
                cout << "CorXarray[" << lastprocesscount << "]=-CorX_X_Dim[" << lastprocesscount << "]+CorXarray[" << lastprocesscount - 1 << "]=" << CorX_X_Dim[lastprocesscount] << "+" << CorXarray[lastprocesscount - 1] << endl;
                cout << "CorYarray[" << lastprocesscount << "]=-CorY_X_Dim[" << lastprocesscount << "]+CorYarray[" << lastprocesscount - 1 << "]=" << CorY_X_Dim[lastprocesscount] << "+" << CorYarray[lastprocesscount - 1] << endl;

            }
            else if (!matchX_OK && matchY_OK)
            {
                corX_XY_Dim = CorX_Y_Dim[lastprocesscount];
                corY_XY_Dim = CorY_Y_Dim[lastprocesscount];
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[midYcount];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[midYcount];
                cout << lastprocesscount << "x方向未找到被y修正" << endl;
                cout << "CorXarray[" << lastprocesscount << "] = CorX_Y_Dim[" << lastprocesscount << "] + CorXarray[" << midYcount << "]=" << corX_XY_Dim << "+" << CorXarray[midYcount] << endl;
                cout << "CorYarray[" << lastprocesscount << "] = CorY_Y_Dim[" << lastprocesscount << "] + CorYarray[" << midYcount << "]=" << corY_XY_Dim << "+" << CorYarray[midYcount] << endl;
            }
            else
            {
                corX_XY_Dim = 0;
                corY_XY_Dim = 0;
                CorXarray[lastprocesscount] = (corX_XY_Dim + CorXarray[lastprocesscount - 1] + CorXarray[midYcount]) / 2;
                CorYarray[lastprocesscount] = (corY_XY_Dim + CorYarray[lastprocesscount - 1] + CorYarray[midYcount]) / 2;
                cout << lastprocesscount << "xy方向都未找到取0" << endl;
                cout << "CorXarray[" << lastprocesscount << "] = ( 0 + " << "CorXarray[" << lastprocesscount - 1 << "] + CorXarray[" << midYcount << "]) / 2 =" << CorXarray[lastprocesscount - 1] << "+" << CorXarray[midYcount] / 2;
                cout << "CorYarray[" << lastprocesscount << "] = ( 0 + " << "CorYarray[" << lastprocesscount - 1 << "] + CorYarray[" << midYcount << "]) / 2 =" << CorYarray[lastprocesscount - 1] << "+" << CorYarray[midYcount] / 2;
            }
        }
        else if (enableXmatch && !enableYmatch)
        {
            if (matchX_OK)
            {
                if (CorOk[lastprocesscount] == 1 && CorOk[lastprocesscount - 1] != 1)
                {
                    CorOk[lastprocesscount - 1] = 1;
                }
                corX_XY_Dim = CorX_X_Dim[lastprocesscount];
                corY_XY_Dim = CorY_X_Dim[lastprocesscount];
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[lastprocesscount - 1];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[lastprocesscount - 1];
                cout << "CorXarray[" << lastprocesscount << "] = CorX_X_Dim[" << lastprocesscount << "] + CorXarray[" << lastprocesscount - 1 << "]=" << corX_XY_Dim << "+" << CorXarray[lastprocesscount - 1] << endl;
                cout << "CorYarray[" << lastprocesscount << "] = CorY_X_Dim[" << lastprocesscount << "] + CorYarray[" << lastprocesscount - 1 << "]=" << corY_XY_Dim << "+" << CorYarray[lastprocesscount - 1] << endl;
            }
            else
            {
                corX_XY_Dim = 0;
                corY_XY_Dim = 0;
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[lastprocesscount - 1];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[lastprocesscount - 1];
                cout << "CorXarray[" << lastprocesscount << "] = 0 + CorXarray[" << lastprocesscount - 1 << "]=" << corX_XY_Dim << "+" << CorXarray[lastprocesscount - 1] << endl;
                cout << "CorYarray[" << lastprocesscount << "] = 0 + CorYarray[" << lastprocesscount - 1 << "]=" << corY_XY_Dim << "+" << CorYarray[lastprocesscount - 1] << endl;
            }
        }
        else if (!enableXmatch && enableYmatch)
        {
            if (matchY_OK)
            {
                corX_XY_Dim = CorX_Y_Dim[lastprocesscount];
                corY_XY_Dim = CorY_Y_Dim[lastprocesscount];
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[midYcount];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[midYcount];
                cout << "CorXarray[" << lastprocesscount << "] = CorX_Y_Dim[" << lastprocesscount << "] + CorXarray[" << midYcount << "]=" << corX_XY_Dim << "+" << CorXarray[midYcount] << endl;
                cout << "CorYarray[" << lastprocesscount << "] = CorY_Y_Dim[" << lastprocesscount << "] + CorYarray[" << midYcount << "]=" << corY_XY_Dim << "+" << CorYarray[midYcount] << endl;
            }
            else
            {
                corX_XY_Dim = 0;
                corY_XY_Dim = 0;
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[midYcount];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[midYcount];
                cout << "CorXarray[" << lastprocesscount << "] = 0 + CorXarray[" << midYcount << "]=" << corX_XY_Dim << "+" << CorXarray[midYcount] << endl;
                cout << "CorYarray[" << lastprocesscount << "] = 0 + CorYarray[" << midYcount << "]=" << corY_XY_Dim << "+" << CorYarray[midYcount] << endl;
            }
        }
        else
        {
            corX_XY_Dim = 0;
            corY_XY_Dim = 0;
            CorXarray[lastprocesscount] = 0;
            CorYarray[lastprocesscount] = 0;
        }

        CorCheckOk[lastprocesscount] = 1;
        SumX_XDim[lastprocesscount / XCount] = SumX_XDim[lastprocesscount / XCount] + CorX_X_Dim[lastprocesscount];
        SumY_XDim[lastprocesscount / XCount] = SumY_XDim[lastprocesscount / XCount] + CorY_X_Dim[lastprocesscount];
        SumX_YDim[lastprocesscount / XCount] = SumX_YDim[lastprocesscount / XCount] + CorX_Y_Dim[lastprocesscount];
        SumY_YDim[lastprocesscount / XCount] = SumY_YDim[lastprocesscount / XCount] + CorY_Y_Dim[lastprocesscount];

        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "%d %d %d %d %d %.2f %.2f %d %d",
            lastprocesscount,
            CorX_X_Dim[lastprocesscount], CorY_X_Dim[lastprocesscount],
            CorX_Y_Dim[lastprocesscount], CorY_Y_Dim[lastprocesscount],
            MatchratioX[lastprocesscount], MatchratioY[lastprocesscount],
            CorXarray[lastprocesscount], CorYarray[lastprocesscount]
        );
        std::string matchmes(buf); 
        LastCorArrayX[lastprocesscount] = CorXarray[lastprocesscount];
        LastCorArrayY[lastprocesscount] = CorYarray[lastprocesscount];
        if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim || LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
        {
            if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim)
                LastCorArrayX[lastprocesscount] = cutX - _cutmarginlim;
            if (LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                LastCorArrayX[lastprocesscount] = -cutX + _cutmarginlim;
            matchmes += " Xcor超 " + std::to_string(LastCorArrayX[lastprocesscount]);
        }
        if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim || LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
        {
            if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim)
                LastCorArrayY[lastprocesscount] = cutY - _cutmarginlim;
            if (LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                LastCorArrayY[lastprocesscount] = -cutY + _cutmarginlim;
            matchmes += " Ycor超 " + std::to_string(LastCorArrayY[lastprocesscount]);
        }

        /////////////////////////////////// 重设临近偏移量，判断越界
        if (enableXmatch && enableYmatch)
        {
            LastCorArrayX[lastprocesscount - 1] = CorXarray[lastprocesscount - 1];
            LastCorArrayY[lastprocesscount - 1] = CorYarray[lastprocesscount - 1];
            LastCorArrayX[lastprocesscount - XCount] = CorXarray[lastprocesscount - XCount];
            LastCorArrayY[lastprocesscount - XCount] = CorYarray[lastprocesscount - XCount];

            if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim ||
                LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
            {
                if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim)
                    LastCorArrayX[lastprocesscount - 1] = cutX - _cutmarginlim;
                if (LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                    LastCorArrayX[lastprocesscount - 1] = -cutX + _cutmarginlim;
            }
            if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim ||
                LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
            {
                if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim)
                    LastCorArrayY[lastprocesscount - 1] = cutY - _cutmarginlim;
                if (LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                    LastCorArrayY[lastprocesscount - 1] = -cutY + _cutmarginlim;
            }

            if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim ||
                LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
            {
                if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim)
                    LastCorArrayX[lastprocesscount - XCount] = cutX - _cutmarginlim;
                if (LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                    LastCorArrayX[lastprocesscount - XCount] = -cutX + _cutmarginlim;
            }
            if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim ||
                LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
            {
                if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim)
                    LastCorArrayY[lastprocesscount - XCount] = cutY - _cutmarginlim;
                if (LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                    LastCorArrayY[lastprocesscount - XCount] = -cutY + _cutmarginlim;
            }

        }

        if (Match && MatchPrint) {
            std::cout << matchmes << '\n';
        }

    }
}

int selectFirst(vector<Mat> curlineImages)
{
    for (int i = AreaStartIndex[0]; i < AreaEndIndex[0] + 1; i++)
    {
        
        if (MatchratioX[i] > matchthreshold_XDir || MatchratioX[i] == 0
            || MatchratioMinX[i] > matchratioRatioThre_XDir || MatchratioMinX[i] == 0 || CorOk[i] == 1)
        {
            continue;
        }
        else
        {
            CorOk[i] = 1;
            cout << i << endl;
            return i;
        }
    }
    return -1;
}

bool matchXOk(int idx)
{
    return !(MatchratioX[idx] > matchthreshold_XDir || MatchratioX[idx] == 0 || MatchratioMinX[idx] > matchratioRatioThre_XDir || MatchratioMinX[idx] == 0);
}
bool matchYOk(int idx)
{
    return !(MatchratioY[idx] > matchthreshold_YDir || MatchratioY[idx] == 0 || MatchratioMinY[idx] > matchratioRatioThre_YDir || MatchratioMinY[idx] == 0);
}

void directSelect(vector<Mat> curlineImages, vector<Mat> prelineImages, int nextlineidx) // nextlineidx：当前是第几行
{
    _imgWforMatchSave = curlineImages[0].cols;
    _imgHforMatchSave = curlineImages[0].rows;

    for (int i = AreaStartIndex[nextlineidx]; i < AreaEndIndex[nextlineidx] + 1; i++)
    {       
        bool enableYmatch = false;
        bool enableXmatch = false;
        int lastprocesscount = i + nextlineidx * XCount;
        int sourceY = 0;
        int templateY = 0;

        if (lastprocesscount % XCount != 0 && Match)
        {
            enableXmatch = true;
        }
        else
        {
            enableXmatch = false;
        }
        if (lastprocesscount / XCount != 0 && Match)
        {
            enableYmatch = true;
        }
        else
        {
            enableYmatch = false;
        }
        if (enableXmatch)
        {
            for (int m = 0; m < matchdevide; m++)
            {
                cv::Point minpoint(0, 0);
                cv::Rect sourceRec(
                    _imgWforMatchSave - cutX - matchW_X_Dim / 2 - corrangeXDir_X,
                    (_imgHforMatchSave - matchH_X_Dim) / 2 - corrangeXDir_Y + m * (matchH_X_Dim / matchdevide),
                    matchW_X_Dim + corrangeXDir_X * 2,
                    matchH_X_Dim / matchdevide + corrangeXDir_Y * 2
                );

                cv::Rect templateRecI(
                    cutX - matchW_X_Dim / 2,
                    (_imgHforMatchSave - matchH_X_Dim) / 2 + m * (matchH_X_Dim / matchdevide),
                    matchW_X_Dim,
                    matchH_X_Dim / matchdevide
                );
                /*Mat a = curlineImages[i - 1](sourceRec);
                Mat b = curlineImages[i](templateRecI);
                Mat c = curlineImages[i - 1];
                Mat d = curlineImages[i];*/

                double matchratioXTemp = 0, matchratioMinXTemp = 0;
                float non_zero_rate = 0.0;
                int bit_depth = 12;
                matchopencv_rgb(
                    curlineImages[i - 1].data,
                    curlineImages[i].data,
                    _imgWforMatchSave, _imgHforMatchSave,
                    _imgWforMatchSave, _imgHforMatchSave,
                    sourceRec, templateRecI,
                    &matchratioXTemp, &matchratioMinXTemp, matchratioMinTre_XDir, &minpoint
                     , non_zero_rate, false, false, 8
                    // ,non_zero_rate, true, false, bit_depth // ScientificResearchFluorescence.dll
                );
                MatchratioX[lastprocesscount] = matchratioXTemp;
                MatchratioMinX[lastprocesscount] = matchratioMinXTemp;

                CorX_X_Dim[lastprocesscount] = minpoint.x - corrangeXDir_X;
                CorY_X_Dim[lastprocesscount] = minpoint.y - corrangeXDir_Y;
                if (MatchratioX[lastprocesscount] <= matchthreshold_XDir && MatchratioMinX[lastprocesscount] <= matchratioRatioThre_XDir &&
                    MatchratioMinX[lastprocesscount] != 0 && MatchratioX[lastprocesscount] != 0)
                    break;
            }
        }
        if (enableYmatch)
        {
            if (YOffsetCorrection == 1)
            {
                int maxY = _imgHforMatchSave - (_imgHforMatchSave - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y + matchH_Y_Dim + corrangeYDir_Y * 2);
                if (YOffsetMax > 0)
                    maxY = YOffsetMax;
                if (sourceY > maxY)
                {
                    sourceY = maxY;
                }
                if (sourceY < -maxY)
                {
                    sourceY = maxY;
                }
                if (templateY > maxY)
                {
                    templateY = maxY;
                }
                if (templateY < -maxY)
                {
                    templateY = -maxY;
                }
            }
            for (int m = 0; m < matchdevide; m++)
            {
                cv::Point minpoint(0, 0);

                cv::Rect sourceRec(
                    (_imgWforMatchSave - matchW_Y_Dim) / 2 - corrangeYDir_X + m * (matchW_Y_Dim / matchdevide),
                    _imgHforMatchSave - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y + sourceY,
                    matchW_Y_Dim / matchdevide + corrangeYDir_X * 2,
                    matchH_Y_Dim + corrangeYDir_Y * 2);

                cv::Rect templateRecI(
                    (_imgWforMatchSave - matchW_Y_Dim) / 2 + m * (matchW_Y_Dim / matchdevide),
                    cutY - matchH_Y_Dim / 2 + templateY,
                    matchW_Y_Dim / matchdevide,
                    matchH_Y_Dim);

                if (i == 29)
                    cout << "153";
                Mat a = prelineImages[i](sourceRec);
                Mat b = curlineImages[i](templateRecI);
                Mat c = prelineImages[i];
                Mat d = curlineImages[i];

                double matchratioYTemp = 0, matchratioMinYTemp = 0;
                float non_zero_rate = 0.0;
                int bit_depth = 12;
                matchopencv_rgb(
                    prelineImages[i].data,
                    curlineImages[i].data,
                    _imgWforMatchSave, _imgHforMatchSave,
                    _imgWforMatchSave, _imgHforMatchSave,
                    sourceRec, templateRecI,
                    &matchratioYTemp, &matchratioMinYTemp, matchratioMinTre_YDir, &minpoint
                     , non_zero_rate, false, false, 8
                    // ,non_zero_rate, true, false, bit_depth // ScientificResearchFluorescence.dll
                );
                MatchratioY[lastprocesscount] = matchratioYTemp;
                MatchratioMinY[lastprocesscount] = matchratioMinYTemp;

                CorX_Y_Dim[lastprocesscount] = minpoint.x - corrangeYDir_X;
                CorY_Y_Dim[lastprocesscount] = minpoint.y - corrangeYDir_Y - templateY;
                if (MatchratioY[lastprocesscount] <= matchthreshold_YDir && MatchratioMinY[lastprocesscount] <= matchratioRatioThre_YDir &&
                    MatchratioMinY[lastprocesscount] != 0 && MatchratioY[lastprocesscount] != 0)
                    break;
            }
        }
    };
    
    if (nextlineidx >= 1)
    {
        //queue<int> matchOkQ;
        int corX_XY_Dim = 0;
        int corY_XY_Dim = 0;
        int lastprocesscount;
        //遍历 已经确定位置的确定其邻居的位置
        for (int i = AreaStartIndex[nextlineidx - 1]; i < AreaEndIndex[nextlineidx - 1] + 1; i++)
        {
            lastprocesscount = i + (nextlineidx - 1) * XCount;
            if ((CorOk[lastprocesscount] == 1) && (CorOk[lastprocesscount - 1] == 0 || CorOk[lastprocesscount + 1] == 0 || CorOk[lastprocesscount - XCount] == 0 || CorOk[lastprocesscount + XCount] == 0))
            {
                queue<int> neighborQ;
                neighborQ.push(lastprocesscount);
                cout << "上一行遗留。CorOk[lastprocesscount] == 1, push:  " << lastprocesscount << endl;

                while (!neighborQ.empty())
                {
                    int tile = neighborQ.front();
                    neighborQ.pop();

                    int row = tile / XCount;
                    int col = tile % XCount;

                    // 左边瓦片入队
                    if ((col > AreaStartIndex[row]) && matchXOk(tile) && CorOk[tile - 1] == 0) {
                        CorOk[tile - 1] = 1;
                        cout << "CorOk[tile - 1] = 1, push:  " << tile - 1 << endl;
                        neighborQ.push(tile - 1);

                        // 参考当前 tile 和 tile - 1 - Xcount
                        if ((CorOk[tile - 1 - XCount] == 1) && (matchYOk(tile - 1)))
                        {
                            CorXarray[tile - 1] = (-CorX_X_Dim[tile] + CorXarray[tile] + CorX_Y_Dim[tile - 1] + CorXarray[tile - 1 - XCount]) / 2;
                            CorYarray[tile - 1] = (-CorY_X_Dim[tile] + CorYarray[tile] + CorY_Y_Dim[tile - 1] + CorYarray[tile - 1 - XCount]) / 2;

                            cout << -CorX_X_Dim[tile] + CorXarray[tile] << " 取平均 " << CorX_Y_Dim[tile - 1] + CorXarray[tile - 1 - XCount] << " 得到 " << CorXarray[tile - 1] << endl;
                            cout << -CorY_X_Dim[tile] + CorYarray[tile] << " 取平均 " << CorY_Y_Dim[tile - 1] + CorYarray[tile - 1 - XCount] << " 得到 " << CorYarray[tile - 1] << endl;
                            /*CorXarray[tile - 1] = -CorX_X_Dim[tile] + CorXarray[tile];/////////////////////////////
                            CorYarray[tile - 1] = -CorY_X_Dim[tile] + CorYarray[tile];////////////////////////////

                            cout << CorXarray[tile - 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile - 1] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile - 1] = -CorX_X_Dim[tile] + CorXarray[tile];/////////////////////////////
                            CorYarray[tile - 1] = -CorY_X_Dim[tile] + CorYarray[tile];////////////////////////////

                            cout << CorXarray[tile - 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile - 1] << " 不取平均 " << endl;
                        }
                        

                    }
                    // 右边瓦片入队
                    if ((col < AreaEndIndex[row]) && matchXOk(tile + 1) && CorOk[tile + 1] == 0) {
                        cout << "CorOk[tile + 1] = 1, push:  " << tile + 1 << endl;
                        CorOk[tile + 1] = 1;
                        neighborQ.push(tile + 1);

                        // 参考当前 tile 和 tile + 1 - Xcount
                        if ((CorOk[tile + 1 - XCount] == 1)&&(matchYOk(tile + 1)))
                        {
                            CorXarray[tile + 1] = (CorXarray[tile] + CorX_X_Dim[tile + 1] + CorX_Y_Dim[tile + 1] + CorXarray[tile + 1 - XCount]) / 2;
                            CorYarray[tile + 1] = (CorYarray[tile] + CorY_X_Dim[tile + 1] + CorY_Y_Dim[tile + 1] + CorYarray[tile + 1 - XCount]) / 2;

                            cout << CorXarray[tile] + CorX_X_Dim[tile + 1] << " 取平均 " << CorX_Y_Dim[tile + 1] + CorXarray[tile + 1 - XCount] << " 得到 " << CorXarray[tile + 1] << endl;
                            cout << CorYarray[tile] + CorY_X_Dim[tile + 1] << " 取平均 " << CorY_Y_Dim[tile + 1] + CorYarray[tile + 1 - XCount] << " 得到 " << CorYarray[tile + 1] << endl;
                            /*CorXarray[tile + 1] = CorXarray[tile] + CorX_X_Dim[tile + 1];/////////////////////////////
                            CorYarray[tile + 1] = CorYarray[tile] + CorY_X_Dim[tile + 1];////////////////////////////

                            cout << CorXarray[tile + 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile + 1] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile + 1] = CorXarray[tile] + CorX_X_Dim[tile + 1];/////////////////////////////
                            CorYarray[tile + 1] = CorYarray[tile] + CorY_X_Dim[tile + 1];////////////////////////////

                            cout << CorXarray[tile + 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile + 1] << " 不取平均 " << endl;
                        }
                        
                    }
                    // 下面瓦片入队
                    if ((row < Row - 1) && matchYOk(tile + XCount) && CorOk[tile + XCount] == 0) {
                        cout << "CorOk[tile + XCount] = 1, push:  " << tile + XCount << endl;
                        CorOk[tile + XCount] = 1;
                        neighborQ.push(tile + XCount);

                        // 参考当前 tile 和 tile + Xcount - 1
                        if ((CorOk[tile + XCount - 1] == 1)&&(matchXOk(tile + XCount)))
                        {
                            CorXarray[tile + XCount] = (CorXarray[tile] + CorX_Y_Dim[tile + XCount] + CorX_X_Dim[tile + XCount] + CorXarray[tile + XCount - 1]) / 2;
                            CorYarray[tile + XCount] = (CorYarray[tile] + CorY_Y_Dim[tile + XCount] + CorY_X_Dim[tile + XCount] + CorYarray[tile + XCount - 1]) / 2;

                            cout << CorXarray[tile] + CorX_Y_Dim[tile + XCount] << " 取平均 " << CorX_X_Dim[tile + XCount] + CorXarray[tile + XCount - 1] << " 得到 " << CorXarray[tile + XCount] << endl;
                            cout << CorYarray[tile] + CorY_Y_Dim[tile + XCount] << " 取平均 " << CorY_X_Dim[tile + XCount] + CorYarray[tile + XCount - 1] << " 得到 " << CorYarray[tile + XCount] << endl;
                            /*CorXarray[tile + XCount] = CorXarray[tile] + CorX_Y_Dim[tile + XCount];/////////////////////////////
                            CorYarray[tile + XCount] = CorYarray[tile] + CorY_Y_Dim[tile + XCount];////////////////////////////

                            cout << CorXarray[tile + XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile + XCount] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile + XCount] = CorXarray[tile] + CorX_Y_Dim[tile + XCount];/////////////////////////////
                            CorYarray[tile + XCount] = CorYarray[tile] + CorY_Y_Dim[tile + XCount];////////////////////////////

                            cout << CorXarray[tile + XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile + XCount] << " 不取平均 " << endl;
                        }
                        
                    }
                    // 上面瓦片入队
                    if (matchYOk(tile) && CorOk[tile - XCount] == 0) {
                        cout << "CorOk[tile - XCount] = 1, push:  " << tile - XCount << endl;
                        CorOk[tile - XCount] = 1;
                        neighborQ.push(tile - XCount);

                        // 参考当前 tile 和 tile - Xcount - 1
                        if ((CorOk[tile - XCount - 1] == 1)&& (matchXOk(tile - XCount)))
                        {
                            CorXarray[tile - XCount] = (CorXarray[tile] - CorX_Y_Dim[tile] + CorX_X_Dim[tile - XCount] + CorXarray[tile - XCount - 1]) / 2;
                            CorYarray[tile - XCount] = (CorYarray[tile] - CorY_Y_Dim[tile] + CorY_X_Dim[tile - XCount] + CorYarray[tile - XCount - 1]) / 2;
                            if (CorXarray[tile] - CorX_Y_Dim[tile] - CorXarray[tile - XCount] > 2 || CorYarray[tile] - CorY_Y_Dim[tile] - CorYarray[tile - XCount] > 2 || CorXarray[tile] - CorX_Y_Dim[tile] - CorXarray[tile - XCount] < -2 || CorYarray[tile] - CorY_Y_Dim[tile] - CorYarray[tile - XCount] < -2)
                                cout << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" << endl;

                            cout << CorXarray[tile] - CorX_Y_Dim[tile] << " 取平均 " << CorX_X_Dim[tile - XCount] + CorXarray[tile - XCount - 1] << " 得到 " << CorXarray[tile - XCount] << endl;
                            cout << CorYarray[tile] - CorY_Y_Dim[tile] << " 取平均 " << CorY_X_Dim[tile - XCount] + CorYarray[tile - XCount - 1] << " 得到 " << CorYarray[tile - XCount] << endl;
                            /*CorXarray[tile - XCount] = CorXarray[tile] - CorX_Y_Dim[tile];/////////////////////////////
                            CorYarray[tile - XCount] = CorYarray[tile] - CorY_Y_Dim[tile];////////////////////////////

                            cout << CorXarray[tile - XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile - XCount] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile - XCount] = CorXarray[tile] - CorX_Y_Dim[tile];/////////////////////////////
                            CorYarray[tile - XCount] = CorYarray[tile] - CorY_Y_Dim[tile];////////////////////////////

                            cout << CorXarray[tile - XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile - XCount] << " 不取平均 " << endl;
                        }                        
                    }
                }
            }
        }
        //遍历 仍未确定邻居的位置作为新的参考点
        for (int i = AreaStartIndex[nextlineidx - 1]; i < AreaEndIndex[nextlineidx - 1] + 1; i++)
        {
            lastprocesscount = i + (nextlineidx - 1) * XCount;
            if ((matchXOk(lastprocesscount) || matchYOk(lastprocesscount + XCount)) && (CorOk[lastprocesscount] == 0))
            //if(CorOk[lastprocesscount] == 0)
            {
                //matchOkQ.push(lastprocesscount);
                corX_XY_Dim = 0;
                corY_XY_Dim = 0;
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[lastprocesscount - 1];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[lastprocesscount - 1];
                queue<int> neighborQ;
                neighborQ.push(lastprocesscount);
                CorOk[lastprocesscount] = 1;
                cout << "初始！！CorOk[lastprocesscount] == 1, push:  " << lastprocesscount << endl;
                while (!neighborQ.empty())
                {
                    int tile = neighborQ.front();
                    neighborQ.pop();
                    int row = tile / XCount;
                    int col = tile % XCount;

                    // 左边瓦片入队
                    if ((col > AreaStartIndex[row]) && matchXOk(tile) && CorOk[tile - 1] == 0) {
                        CorOk[tile - 1] = 1;
                        cout << "CorOk[tile - 1] = 1, push:  " << tile - 1 << endl;
                        neighborQ.push(tile - 1);

                        // 参考当前 tile 和 tile - 1 - Xcount
                        if ((CorOk[tile - 1 - XCount] == 1) && (matchYOk(tile - 1)))
                        {
                            CorXarray[tile - 1] = (-CorX_X_Dim[tile] + CorXarray[tile] + CorX_Y_Dim[tile - 1] + CorXarray[tile - 1 - XCount]) / 2;
                            CorYarray[tile - 1] = (-CorY_X_Dim[tile] + CorYarray[tile] + CorY_Y_Dim[tile - 1] + CorYarray[tile - 1 - XCount]) / 2;

                            cout << -CorX_X_Dim[tile] + CorXarray[tile] << " 取平均 " << CorX_Y_Dim[tile - 1] + CorXarray[tile - 1 - XCount] << " 得到 " << CorXarray[tile - 1] << endl;
                            cout << -CorY_X_Dim[tile] + CorYarray[tile] << " 取平均 " << CorY_Y_Dim[tile - 1] + CorYarray[tile - 1 - XCount] << " 得到 " << CorYarray[tile - 1] << endl;
                            /*CorXarray[tile - 1] = -CorX_X_Dim[tile] + CorXarray[tile];/////////////////////////////
                            CorYarray[tile - 1] = -CorY_X_Dim[tile] + CorYarray[tile];////////////////////////////

                            cout << CorXarray[tile - 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile - 1] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile - 1] = -CorX_X_Dim[tile] + CorXarray[tile];/////////////////////////////
                            CorYarray[tile - 1] = -CorY_X_Dim[tile] + CorYarray[tile];////////////////////////////

                            cout << CorXarray[tile - 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile - 1] << " 不取平均 " << endl;
                        }


                    }
                    // 右边瓦片入队
                    if ((col < AreaEndIndex[row]) && matchXOk(tile + 1) && CorOk[tile + 1] == 0) {
                        cout << "CorOk[tile + 1] = 1, push:  " << tile + 1 << endl;
                        CorOk[tile + 1] = 1;
                        neighborQ.push(tile + 1);

                        // 参考当前 tile 和 tile + 1 - Xcount
                        if ((CorOk[tile + 1 - XCount] == 1) && (matchYOk(tile + 1)))
                        {
                             CorXarray[tile + 1] = (CorXarray[tile] + CorX_X_Dim[tile + 1] + CorX_Y_Dim[tile + 1] + CorXarray[tile + 1 - XCount]) / 2;
                             CorYarray[tile + 1] = (CorYarray[tile] + CorY_X_Dim[tile + 1] + CorY_Y_Dim[tile + 1] + CorYarray[tile + 1 - XCount]) / 2;

                             cout << CorXarray[tile] + CorX_X_Dim[tile + 1] << " 取平均 " << CorX_Y_Dim[tile + 1] + CorXarray[tile + 1 - XCount] << " 得到 " << CorXarray[tile + 1] << endl;
                             cout << CorYarray[tile] + CorY_X_Dim[tile + 1] << " 取平均 " << CorY_Y_Dim[tile + 1] + CorYarray[tile + 1 - XCount] << " 得到 " << CorYarray[tile + 1] << endl;
                            /*CorXarray[tile + 1] = CorXarray[tile] + CorX_X_Dim[tile + 1];/////////////////////////////
                            CorYarray[tile + 1] = CorYarray[tile] + CorY_X_Dim[tile + 1];////////////////////////////

                            cout << CorXarray[tile + 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile + 1] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile + 1] = CorXarray[tile] + CorX_X_Dim[tile + 1];/////////////////////////////
                            CorYarray[tile + 1] = CorYarray[tile] + CorY_X_Dim[tile + 1];////////////////////////////

                            cout << CorXarray[tile + 1] << " 不取平均 " << endl;
                            cout << CorYarray[tile + 1] << " 不取平均 " << endl;
                        }

                    }
                    // 下面瓦片入队
                    if ((row < Row - 1) && matchYOk(tile + XCount) && CorOk[tile + XCount] == 0) {
                        cout << "CorOk[tile + XCount] = 1, push:  " << tile + XCount << endl;
                        CorOk[tile + XCount] = 1;
                        neighborQ.push(tile + XCount);

                        // 参考当前 tile 和 tile + Xcount - 1
                        if ((CorOk[tile + XCount - 1] == 1) && (matchXOk(tile + XCount)))
                        {
                            CorXarray[tile + XCount] = (CorXarray[tile] + CorX_Y_Dim[tile + XCount] + CorX_X_Dim[tile + XCount] + CorXarray[tile + XCount - 1]) / 2;
                            CorYarray[tile + XCount] = (CorYarray[tile] + CorY_Y_Dim[tile + XCount] + CorY_X_Dim[tile + XCount] + CorYarray[tile + XCount - 1]) / 2;

                            cout << CorXarray[tile] + CorX_Y_Dim[tile + XCount] << " 取平均 " << CorX_X_Dim[tile + XCount] + CorXarray[tile + XCount - 1] << " 得到 " << CorXarray[tile + XCount] << endl;
                            cout << CorYarray[tile] + CorY_Y_Dim[tile + XCount] << " 取平均 " << CorY_X_Dim[tile + XCount] + CorYarray[tile + XCount - 1] << " 得到 " << CorYarray[tile + XCount] << endl;
                            /*CorXarray[tile + XCount] = CorXarray[tile] + CorX_Y_Dim[tile + XCount];/////////////////////////////
                            CorYarray[tile + XCount] = CorYarray[tile] + CorY_Y_Dim[tile + XCount];////////////////////////////

                            cout << CorXarray[tile + XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile + XCount] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile + XCount] = CorXarray[tile] + CorX_Y_Dim[tile + XCount];/////////////////////////////
                            CorYarray[tile + XCount] = CorYarray[tile] + CorY_Y_Dim[tile + XCount];////////////////////////////

                            cout << CorXarray[tile + XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile + XCount] << " 不取平均 " << endl;
                        }

                    }
                    // 上面瓦片入队
                    if (matchYOk(tile) && CorOk[tile - XCount] == 0) {
                        cout << "CorOk[tile - XCount] = 1, push:  " << tile - XCount << endl;
                        CorOk[tile - XCount] = 1;
                        neighborQ.push(tile - XCount);

                        // 参考当前 tile 和 tile - Xcount - 1
                        if ((CorOk[tile - XCount - 1] == 1) && (matchXOk(tile - XCount)))
                        {
                            CorXarray[tile - XCount] = (CorXarray[tile] - CorX_Y_Dim[tile] + CorX_X_Dim[tile - XCount] + CorXarray[tile - XCount - 1]) / 2;
                            CorYarray[tile - XCount] = (CorYarray[tile] - CorY_Y_Dim[tile] + CorY_X_Dim[tile - XCount] + CorYarray[tile - XCount - 1]) / 2;

                            cout << CorXarray[tile] - CorX_Y_Dim[tile] << " 取平均 " << CorX_X_Dim[tile - XCount] + CorXarray[tile - XCount - 1] << " 得到 " << CorXarray[tile - XCount] << endl;
                            cout << CorYarray[tile] - CorY_Y_Dim[tile] << " 取平均 " << CorY_X_Dim[tile - XCount] + CorYarray[tile - XCount - 1] << " 得到 " << CorYarray[tile - XCount] << endl;
                            /*CorXarray[tile - XCount] = CorXarray[tile] - CorX_Y_Dim[tile];/////////////////////////////
                            CorYarray[tile - XCount] = CorYarray[tile] - CorY_Y_Dim[tile];////////////////////////////

                            cout << CorXarray[tile - XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile - XCount] << " 不取平均 " << endl;*/
                        }
                        else
                        {
                            CorXarray[tile - XCount] = CorXarray[tile] - CorX_Y_Dim[tile];/////////////////////////////
                            CorYarray[tile - XCount] = CorYarray[tile] - CorY_Y_Dim[tile];////////////////////////////

                            cout << CorXarray[tile - XCount] << " 不取平均 " << endl;
                            cout << CorYarray[tile - XCount] << " 不取平均 " << endl;
                        }
                    }
                }
            }
        }
        //判断临界
        for (int i = AreaStartIndex[nextlineidx - 1]; i < AreaEndIndex[nextlineidx - 1] + 1; i++)
        {
            bool enableYmatch = false;//Y是否需要处理
            bool enableXmatch = false;//X是否需要处理
            int lastprocesscount = i + (nextlineidx - 1) * XCount;
            enableXmatch = (lastprocesscount % XCount != 0) && (Match);
            enableYmatch = (lastprocesscount / XCount != 0) && (Match);
         
            CorCheckOk[lastprocesscount] = 1;
            SumX_XDim[lastprocesscount / XCount] = SumX_XDim[lastprocesscount / XCount] + CorX_X_Dim[lastprocesscount];
            SumY_XDim[lastprocesscount / XCount] = SumY_XDim[lastprocesscount / XCount] + CorY_X_Dim[lastprocesscount];
            SumX_YDim[lastprocesscount / XCount] = SumX_YDim[lastprocesscount / XCount] + CorX_Y_Dim[lastprocesscount];
            SumY_YDim[lastprocesscount / XCount] = SumY_YDim[lastprocesscount / XCount] + CorY_Y_Dim[lastprocesscount];

            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "%d %d %d %d %d %.2f %.2f %d %d",
                lastprocesscount,
                CorX_X_Dim[lastprocesscount], CorY_X_Dim[lastprocesscount],
                CorX_Y_Dim[lastprocesscount], CorY_Y_Dim[lastprocesscount],
                MatchratioX[lastprocesscount], MatchratioY[lastprocesscount],
                CorXarray[lastprocesscount], CorYarray[lastprocesscount]
            );
            std::string matchmes(buf);
            LastCorArrayX[lastprocesscount] = CorXarray[lastprocesscount];
            LastCorArrayY[lastprocesscount] = CorYarray[lastprocesscount];
            if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim || LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
            {
                if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim)
                    LastCorArrayX[lastprocesscount] = cutX - _cutmarginlim;
                if (LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                    LastCorArrayX[lastprocesscount] = -cutX + _cutmarginlim;
                matchmes += " Xcor超 " + std::to_string(LastCorArrayX[lastprocesscount]);
            }
            if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim || LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
            {
                if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim)
                    LastCorArrayY[lastprocesscount] = cutY - _cutmarginlim;
                if (LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                    LastCorArrayY[lastprocesscount] = -cutY + _cutmarginlim;
                matchmes += " Ycor超 " + std::to_string(LastCorArrayY[lastprocesscount]);
            }

            /////////////////////////////////// 重设临近偏移量，判断越界
            if (enableXmatch && enableYmatch)
            {
                LastCorArrayX[lastprocesscount - 1] = CorXarray[lastprocesscount - 1];
                LastCorArrayY[lastprocesscount - 1] = CorYarray[lastprocesscount - 1];
                LastCorArrayX[lastprocesscount - XCount] = CorXarray[lastprocesscount - XCount];
                LastCorArrayY[lastprocesscount - XCount] = CorYarray[lastprocesscount - XCount];

                if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim ||
                    LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount - 1] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount - 1] = -cutX + _cutmarginlim;
                }
                if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim ||
                    LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount - 1] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount - 1] = -cutY + _cutmarginlim;
                }

                if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim ||
                    LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount - XCount] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount - XCount] = -cutX + _cutmarginlim;
                }
                if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim ||
                    LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount - XCount] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount - XCount] = -cutY + _cutmarginlim;
                }

            }

            if (Match && MatchPrint) {
                std::cout << matchmes << '\n';
            }
        }
        if (nextlineidx == Row - 1)
        {
            for (int i = AreaStartIndex[nextlineidx]; i < AreaEndIndex[nextlineidx] + 1; i++)
            {
                bool enableYmatch = false;//Y是否需要处理
                bool enableXmatch = false;//X是否需要处理
                int lastprocesscount = i + nextlineidx * XCount;
                enableXmatch = (lastprocesscount % XCount != 0) && (Match);
                enableYmatch = (lastprocesscount / XCount != 0) && (Match);

                CorCheckOk[lastprocesscount] = 1;
                SumX_XDim[lastprocesscount / XCount] = SumX_XDim[lastprocesscount / XCount] + CorX_X_Dim[lastprocesscount];
                SumY_XDim[lastprocesscount / XCount] = SumY_XDim[lastprocesscount / XCount] + CorY_X_Dim[lastprocesscount];
                SumX_YDim[lastprocesscount / XCount] = SumX_YDim[lastprocesscount / XCount] + CorX_Y_Dim[lastprocesscount];
                SumY_YDim[lastprocesscount / XCount] = SumY_YDim[lastprocesscount / XCount] + CorY_Y_Dim[lastprocesscount];

                char buf[256];
                std::snprintf(
                    buf, sizeof(buf),
                    "%d %d %d %d %d %.2f %.2f %d %d",
                    lastprocesscount,
                    CorX_X_Dim[lastprocesscount], CorY_X_Dim[lastprocesscount],
                    CorX_Y_Dim[lastprocesscount], CorY_Y_Dim[lastprocesscount],
                    MatchratioX[lastprocesscount], MatchratioY[lastprocesscount],
                    CorXarray[lastprocesscount], CorYarray[lastprocesscount]
                );
                std::string matchmes(buf);
                LastCorArrayX[lastprocesscount] = CorXarray[lastprocesscount];
                LastCorArrayY[lastprocesscount] = CorYarray[lastprocesscount];
                if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim || LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount] = -cutX + _cutmarginlim;
                    matchmes += " Xcor超 " + std::to_string(LastCorArrayX[lastprocesscount]);
                }
                if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim || LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount] = -cutY + _cutmarginlim;
                    matchmes += " Ycor超 " + std::to_string(LastCorArrayY[lastprocesscount]);
                }

                /////////////////////////////////// 重设临近偏移量，判断越界
                if (enableXmatch && enableYmatch)
                {
                    LastCorArrayX[lastprocesscount - 1] = CorXarray[lastprocesscount - 1];
                    LastCorArrayY[lastprocesscount - 1] = CorYarray[lastprocesscount - 1];
                    LastCorArrayX[lastprocesscount - XCount] = CorXarray[lastprocesscount - XCount];
                    LastCorArrayY[lastprocesscount - XCount] = CorYarray[lastprocesscount - XCount];

                    if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim ||
                        LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                    {
                        if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim)
                            LastCorArrayX[lastprocesscount - 1] = cutX - _cutmarginlim;
                        if (LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                            LastCorArrayX[lastprocesscount - 1] = -cutX + _cutmarginlim;
                    }
                    if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim ||
                        LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                    {
                        if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim)
                            LastCorArrayY[lastprocesscount - 1] = cutY - _cutmarginlim;
                        if (LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                            LastCorArrayY[lastprocesscount - 1] = -cutY + _cutmarginlim;
                    }

                    if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim ||
                        LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                    {
                        if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim)
                            LastCorArrayX[lastprocesscount - XCount] = cutX - _cutmarginlim;
                        if (LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                            LastCorArrayX[lastprocesscount - XCount] = -cutX + _cutmarginlim;
                    }
                    if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim ||
                        LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                    {
                        if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim)
                            LastCorArrayY[lastprocesscount - XCount] = cutY - _cutmarginlim;
                        if (LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                            LastCorArrayY[lastprocesscount - XCount] = -cutY + _cutmarginlim;
                    }

                }

                if (Match && MatchPrint) {
                    std::cout << matchmes << '\n';
                }
            }

        }
    }
    
    
}


void match2Rows(vector<Mat> curlineImages, vector<Mat> prelineImages, int nextlineidx) // nextlineidx：当前是第几行
{
    _imgWforMatchSave = curlineImages[0].cols;
    _imgHforMatchSave = curlineImages[0].rows;

    for (int i = AreaStartIndex[nextlineidx]; i < AreaEndIndex[nextlineidx] + 1; i++)
    {
        bool enableYmatch = false;
        bool enableXmatch = false;
        int lastprocesscount = i + nextlineidx * XCount;
        int sourceY = 0;
        int templateY = 0;

        if (lastprocesscount % XCount != 0 && Match)
        {
            enableXmatch = true;
        }
        else
        {
            enableXmatch = false;
        }
        if (lastprocesscount / XCount != 0 && Match)
        {
            enableYmatch = true;
        }
        else
        {
            enableYmatch = false;
        }
        if (enableXmatch)
        {
            for (int m = 0; m < matchdevide; m++)
            {
                cv::Point minpoint(0, 0);
                cv::Rect sourceRec(
                    _imgWforMatchSave - cutX - matchW_X_Dim / 2 - corrangeXDir_X,
                    (_imgHforMatchSave - matchH_X_Dim) / 2 - corrangeXDir_Y + m * (matchH_X_Dim / matchdevide),
                    matchW_X_Dim + corrangeXDir_X * 2,
                    matchH_X_Dim / matchdevide + corrangeXDir_Y * 2
                );

                cv::Rect templateRecI(
                    cutX - matchW_X_Dim / 2,
                    (_imgHforMatchSave - matchH_X_Dim) / 2 + m * (matchH_X_Dim / matchdevide),
                    matchW_X_Dim,
                    matchH_X_Dim / matchdevide
                );
                /*Mat a = curlineImages[i - 1](sourceRec);
                Mat b = curlineImages[i](templateRecI);
                Mat c = curlineImages[i - 1];
                Mat d = curlineImages[i];*/

                double matchratioXTemp = 0, matchratioMinXTemp = 0;
                float non_zero_rate = 0.0;
                int bit_depth = 12;
                matchopencv_rgb(
                    curlineImages[i - 1].data,
                    curlineImages[i].data,
                    _imgWforMatchSave, _imgHforMatchSave,
                    _imgWforMatchSave, _imgHforMatchSave,
                    sourceRec, templateRecI,
                    &matchratioXTemp, &matchratioMinXTemp, matchratioMinTre_XDir, &minpoint
                     , non_zero_rate, false, false, 8
                    // ,non_zero_rate, true, false, bit_depth // ScientificResearchFluorescence.dll
                );
                MatchratioX[lastprocesscount] = matchratioXTemp;
                MatchratioMinX[lastprocesscount] = matchratioMinXTemp;

                CorX_X_Dim[lastprocesscount] = minpoint.x - corrangeXDir_X;
                CorY_X_Dim[lastprocesscount] = minpoint.y - corrangeXDir_Y;
                if (MatchratioX[lastprocesscount] <= matchthreshold_XDir && MatchratioMinX[lastprocesscount] <= matchratioRatioThre_XDir &&
                    MatchratioMinX[lastprocesscount] != 0 && MatchratioX[lastprocesscount] != 0)
                    break;
            }
        }
        if (enableYmatch)
        {
            if (YOffsetCorrection == 1)
            {
                int maxY = _imgHforMatchSave - (_imgHforMatchSave - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y + matchH_Y_Dim + corrangeYDir_Y * 2);
                if (YOffsetMax > 0)
                    maxY = YOffsetMax;
                if (sourceY > maxY)
                {
                    sourceY = maxY;
                }
                if (sourceY < -maxY)
                {
                    sourceY = maxY;
                }
                if (templateY > maxY)
                {
                    templateY = maxY;
                }
                if (templateY < -maxY)
                {
                    templateY = -maxY;
                }
            }
            for (int m = 0; m < matchdevide; m++)
            {
                cv::Point minpoint(0, 0);

                cv::Rect sourceRec(
                    (_imgWforMatchSave - matchW_Y_Dim) / 2 - corrangeYDir_X + m * (matchW_Y_Dim / matchdevide),
                    _imgHforMatchSave - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y + sourceY,
                    matchW_Y_Dim / matchdevide + corrangeYDir_X * 2,
                    matchH_Y_Dim + corrangeYDir_Y * 2);

                cv::Rect templateRecI(
                    (_imgWforMatchSave - matchW_Y_Dim) / 2 + m * (matchW_Y_Dim / matchdevide),
                    cutY - matchH_Y_Dim / 2 + templateY,
                    matchW_Y_Dim / matchdevide,
                    matchH_Y_Dim);

                if (i == 29)
                    cout << "153";
                Mat a = prelineImages[i](sourceRec);
                Mat b = curlineImages[i](templateRecI);
                Mat c = prelineImages[i];
                Mat d = curlineImages[i];

                double matchratioYTemp = 0, matchratioMinYTemp = 0;
                float non_zero_rate = 0.0;
                int bit_depth = 12;
                matchopencv_rgb(
                    prelineImages[i].data,
                    curlineImages[i].data,
                    _imgWforMatchSave, _imgHforMatchSave,
                    _imgWforMatchSave, _imgHforMatchSave,
                    sourceRec, templateRecI,
                    &matchratioYTemp, &matchratioMinYTemp, matchratioMinTre_YDir, &minpoint
                     , non_zero_rate, false, false, 8
                    // ,non_zero_rate, true, false, bit_depth // ScientificResearchFluorescence.dll
                );
                MatchratioY[lastprocesscount] = matchratioYTemp;
                MatchratioMinY[lastprocesscount] = matchratioMinYTemp;

                CorX_Y_Dim[lastprocesscount] = minpoint.x - corrangeYDir_X;
                CorY_Y_Dim[lastprocesscount] = minpoint.y - corrangeYDir_Y - templateY;
                if (MatchratioY[lastprocesscount] <= matchthreshold_YDir && MatchratioMinY[lastprocesscount] <= matchratioRatioThre_YDir &&
                    MatchratioMinY[lastprocesscount] != 0 && MatchratioY[lastprocesscount] != 0)
                    break;
            }
        }
    };

}

void select3Rows(int thirdlineidx)
{
    if (thirdlineidx >= 2)
    {
        //queue<int> matchOkQ;
        int corX_XY_Dim = 0;
        int corY_XY_Dim = 0;
        int lastprocesscount;
        //遍历 已经确定位置的确定其邻居的位置
        for (int i = AreaStartIndex[thirdlineidx - 2]; i < AreaEndIndex[thirdlineidx - 2] + 1; i++)
        {
            lastprocesscount = i + (thirdlineidx - 2) * XCount;
            if (CorOk[lastprocesscount] == 1)
            {
                queue<int> neighborQ;
                neighborQ.push(lastprocesscount);
                cout << "上一行遗留。CorOk[lastprocesscount] == 1, push:  " << lastprocesscount << endl;

                while (!neighborQ.empty())
                {
                    int tile = neighborQ.front();
                    neighborQ.pop();

                    int row = tile / XCount;
                    int col = tile % XCount;

                    if ((col > AreaStartIndex[row]) && !(MatchratioX[tile] > matchthreshold_XDir || MatchratioX[tile] == 0 || MatchratioMinX[tile] > matchratioRatioThre_XDir || MatchratioMinX[tile] == 0 || CorOk[tile - 1] == 1)) {
                        CorOk[tile - 1] = 1;
                        neighborQ.push(tile - 1);
                        cout << "CorOk[tile - 1] = 1, push:  " << tile - 1 << endl;

                        CorXarray[tile - 1] = -CorX_X_Dim[tile] + CorXarray[tile];/////////////////////////////
                        CorYarray[tile - 1] = -CorY_X_Dim[tile] + CorYarray[tile];////////////////////////////

                    }
                    if ((col < AreaEndIndex[row]) && matchXOk(tile + 1)) {
                        CorOk[tile + 1] = 1;
                        neighborQ.push(tile + 1);
                        cout << "CorOk[tile + 1] = 1, push:  " << tile + 1 << endl;

                        CorXarray[tile + 1] = CorXarray[tile] + CorX_X_Dim[tile + 1];/////////////////////////////
                        CorYarray[tile + 1] = CorYarray[tile] + CorY_X_Dim[tile + 1];////////////////////////////
                    }
                    if ((row < Row - 1) && matchYOk(tile + XCount)) {
                        CorOk[tile + XCount] = 1;
                        neighborQ.push(tile + XCount);
                        cout << "CorOk[tile + XCount] = 1, push:  " << tile + XCount << endl;
                        
                        CorXarray[tile + XCount] = CorXarray[tile] + CorX_Y_Dim[tile + XCount];/////////////////////////////
                        CorYarray[tile + XCount] = CorYarray[tile] + CorY_Y_Dim[tile + XCount];////////////////////////////
                    }
                }
            }
        }
        //遍历 仍未确定邻居的位置作为新的参考点
        for (int i = AreaStartIndex[thirdlineidx - 2]; i < AreaEndIndex[thirdlineidx - 2] + 1; i++)
        {
            lastprocesscount = i + (thirdlineidx - 2) * XCount;
            if (matchXOk(lastprocesscount) || matchYOk(lastprocesscount + XCount))
            {
                //matchOkQ.push(lastprocesscount);
                corX_XY_Dim = 0;
                corY_XY_Dim = 0;
                CorXarray[lastprocesscount] = corX_XY_Dim + CorXarray[lastprocesscount - 1];
                CorYarray[lastprocesscount] = corY_XY_Dim + CorYarray[lastprocesscount - 1];
                queue<int> neighborQ;
                neighborQ.push(lastprocesscount);
                CorOk[lastprocesscount] = 1;
                cout << "初始！！CorOk[lastprocesscount] == 1, push:  " << lastprocesscount << endl;

                while (!neighborQ.empty())
                {
                    int tile = neighborQ.front();
                    neighborQ.pop();
                    int row = tile / XCount;
                    int col = tile % XCount;

                    if ((col > AreaStartIndex[row]) && !(MatchratioX[tile] > matchthreshold_XDir || MatchratioX[tile] == 0 || MatchratioMinX[tile] > matchratioRatioThre_XDir || MatchratioMinX[tile] == 0 || CorOk[tile - 1] == 1)) {
                        CorOk[tile - 1] = 1;
                        neighborQ.push(tile - 1);
                        cout << "CorOk[tile - 1] = 1, push:  " << tile - 1 << endl;

                        CorXarray[tile - 1] = -CorX_X_Dim[tile] + CorXarray[tile];/////////////////////////////
                        CorYarray[tile - 1] = -CorY_X_Dim[tile] + CorYarray[tile];////////////////////////////

                    }
                    if ((col < AreaEndIndex[row]) && matchXOk(tile + 1)) {
                        CorOk[tile + 1] = 1;
                        neighborQ.push(tile + 1);
                        cout << "CorOk[tile + 1] = 1, push:  " << tile + 1 << endl;

                        CorXarray[tile + 1] = CorXarray[tile] + CorX_X_Dim[tile + 1];/////////////////////////////
                        CorYarray[tile + 1] = CorYarray[tile] + CorY_X_Dim[tile + 1];////////////////////////////
                    }
                    if ((row < Row - 1) && matchYOk(tile + XCount)) {
                        CorOk[tile + XCount] = 1;
                        neighborQ.push(tile + XCount);
                        cout << "CorOk[tile + XCount] = 1, push:  " << tile + XCount << endl;

                        CorXarray[tile + XCount] = CorXarray[tile] + CorX_Y_Dim[tile + XCount];/////////////////////////////
                        CorYarray[tile + XCount] = CorYarray[tile] + CorY_Y_Dim[tile + XCount];////////////////////////////
                    }
                }
            }
        }
        //判断临界
        for (int i = AreaStartIndex[thirdlineidx - 2]; i < AreaEndIndex[thirdlineidx - 2] + 1; i++)
        {
            bool enableYmatch = false;//Y是否需要处理
            bool enableXmatch = false;//X是否需要处理
            int lastprocesscount = i + (thirdlineidx - 2) * XCount;
            enableXmatch = (lastprocesscount % XCount != 0) && (Match);
            enableYmatch = (lastprocesscount / XCount != 0) && (Match);

            CorCheckOk[lastprocesscount] = 1;
            SumX_XDim[lastprocesscount / XCount] = SumX_XDim[lastprocesscount / XCount] + CorX_X_Dim[lastprocesscount];
            SumY_XDim[lastprocesscount / XCount] = SumY_XDim[lastprocesscount / XCount] + CorY_X_Dim[lastprocesscount];
            SumX_YDim[lastprocesscount / XCount] = SumX_YDim[lastprocesscount / XCount] + CorX_Y_Dim[lastprocesscount];
            SumY_YDim[lastprocesscount / XCount] = SumY_YDim[lastprocesscount / XCount] + CorY_Y_Dim[lastprocesscount];

            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "%d %d %d %d %d %.2f %.2f %d %d",
                lastprocesscount,
                CorX_X_Dim[lastprocesscount], CorY_X_Dim[lastprocesscount],
                CorX_Y_Dim[lastprocesscount], CorY_Y_Dim[lastprocesscount],
                MatchratioX[lastprocesscount], MatchratioY[lastprocesscount],
                CorXarray[lastprocesscount], CorYarray[lastprocesscount]
            );
            std::string matchmes(buf);
            LastCorArrayX[lastprocesscount] = CorXarray[lastprocesscount];
            LastCorArrayY[lastprocesscount] = CorYarray[lastprocesscount];
            if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim || LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
            {
                if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim)
                    LastCorArrayX[lastprocesscount] = cutX - _cutmarginlim;
                if (LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                    LastCorArrayX[lastprocesscount] = -cutX + _cutmarginlim;
                matchmes += " Xcor超 " + std::to_string(LastCorArrayX[lastprocesscount]);
            }
            if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim || LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
            {
                if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim)
                    LastCorArrayY[lastprocesscount] = cutY - _cutmarginlim;
                if (LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                    LastCorArrayY[lastprocesscount] = -cutY + _cutmarginlim;
                matchmes += " Ycor超 " + std::to_string(LastCorArrayY[lastprocesscount]);
            }

            /////////////////////////////////// 重设临近偏移量，判断越界
            if (enableXmatch && enableYmatch)
            {
                LastCorArrayX[lastprocesscount - 1] = CorXarray[lastprocesscount - 1];
                LastCorArrayY[lastprocesscount - 1] = CorYarray[lastprocesscount - 1];
                LastCorArrayX[lastprocesscount - XCount] = CorXarray[lastprocesscount - XCount];
                LastCorArrayY[lastprocesscount - XCount] = CorYarray[lastprocesscount - XCount];

                if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim ||
                    LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount - 1] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount - 1] = -cutX + _cutmarginlim;
                }
                if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim ||
                    LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount - 1] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount - 1] = -cutY + _cutmarginlim;
                }

                if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim ||
                    LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount - XCount] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount - XCount] = -cutX + _cutmarginlim;
                }
                if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim ||
                    LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount - XCount] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount - XCount] = -cutY + _cutmarginlim;
                }

            }

            if (Match && MatchPrint) {
                std::cout << matchmes << '\n';
            }
        }
        if (thirdlineidx - 2 == Row - 2)
        {
            for (int i = AreaStartIndex[thirdlineidx - 1]; i < AreaEndIndex[thirdlineidx - 1] + 1; i++)
            {
                bool enableYmatch = false;//Y是否需要处理
                bool enableXmatch = false;//X是否需要处理
                int lastprocesscount = i + (thirdlineidx - 1) * XCount;
                enableXmatch = (lastprocesscount % XCount != 0) && (Match);
                enableYmatch = (lastprocesscount / XCount != 0) && (Match);

                CorCheckOk[lastprocesscount] = 1;
                SumX_XDim[lastprocesscount / XCount] = SumX_XDim[lastprocesscount / XCount] + CorX_X_Dim[lastprocesscount];
                SumY_XDim[lastprocesscount / XCount] = SumY_XDim[lastprocesscount / XCount] + CorY_X_Dim[lastprocesscount];
                SumX_YDim[lastprocesscount / XCount] = SumX_YDim[lastprocesscount / XCount] + CorX_Y_Dim[lastprocesscount];
                SumY_YDim[lastprocesscount / XCount] = SumY_YDim[lastprocesscount / XCount] + CorY_Y_Dim[lastprocesscount];

                char buf[256];
                std::snprintf(
                    buf, sizeof(buf),
                    "%d %d %d %d %d %.2f %.2f %d %d",
                    lastprocesscount,
                    CorX_X_Dim[lastprocesscount], CorY_X_Dim[lastprocesscount],
                    CorX_Y_Dim[lastprocesscount], CorY_Y_Dim[lastprocesscount],
                    MatchratioX[lastprocesscount], MatchratioY[lastprocesscount],
                    CorXarray[lastprocesscount], CorYarray[lastprocesscount]
                );
                std::string matchmes(buf);
                LastCorArrayX[lastprocesscount] = CorXarray[lastprocesscount];
                LastCorArrayY[lastprocesscount] = CorYarray[lastprocesscount];
                if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim || LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount] = -cutX + _cutmarginlim;
                    matchmes += " Xcor超 " + std::to_string(LastCorArrayX[lastprocesscount]);
                }
                if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim || LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount] = -cutY + _cutmarginlim;
                    matchmes += " Ycor超 " + std::to_string(LastCorArrayY[lastprocesscount]);
                }

                /////////////////////////////////// 重设临近偏移量，判断越界
                if (enableXmatch && enableYmatch)
                {
                    LastCorArrayX[lastprocesscount - 1] = CorXarray[lastprocesscount - 1];
                    LastCorArrayY[lastprocesscount - 1] = CorYarray[lastprocesscount - 1];
                    LastCorArrayX[lastprocesscount - XCount] = CorXarray[lastprocesscount - XCount];
                    LastCorArrayY[lastprocesscount - XCount] = CorYarray[lastprocesscount - XCount];

                    if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim ||
                        LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                    {
                        if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim)
                            LastCorArrayX[lastprocesscount - 1] = cutX - _cutmarginlim;
                        if (LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                            LastCorArrayX[lastprocesscount - 1] = -cutX + _cutmarginlim;
                    }
                    if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim ||
                        LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                    {
                        if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim)
                            LastCorArrayY[lastprocesscount - 1] = cutY - _cutmarginlim;
                        if (LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                            LastCorArrayY[lastprocesscount - 1] = -cutY + _cutmarginlim;
                    }

                    if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim ||
                        LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                    {
                        if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim)
                            LastCorArrayX[lastprocesscount - XCount] = cutX - _cutmarginlim;
                        if (LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                            LastCorArrayX[lastprocesscount - XCount] = -cutX + _cutmarginlim;
                    }
                    if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim ||
                        LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                    {
                        if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim)
                            LastCorArrayY[lastprocesscount - XCount] = cutY - _cutmarginlim;
                        if (LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                            LastCorArrayY[lastprocesscount - XCount] = -cutY + _cutmarginlim;
                    }

                }

                if (Match && MatchPrint) {
                    std::cout << matchmes << '\n';
                }
            }
            for (int i = AreaStartIndex[thirdlineidx]; i < AreaEndIndex[thirdlineidx] + 1; i++)
            {
                bool enableYmatch = false;//Y是否需要处理
                bool enableXmatch = false;//X是否需要处理
                int lastprocesscount = i + (thirdlineidx) * XCount;
                enableXmatch = (lastprocesscount % XCount != 0) && (Match);
                enableYmatch = (lastprocesscount / XCount != 0) && (Match);

                CorCheckOk[lastprocesscount] = 1;
                SumX_XDim[lastprocesscount / XCount] = SumX_XDim[lastprocesscount / XCount] + CorX_X_Dim[lastprocesscount];
                SumY_XDim[lastprocesscount / XCount] = SumY_XDim[lastprocesscount / XCount] + CorY_X_Dim[lastprocesscount];
                SumX_YDim[lastprocesscount / XCount] = SumX_YDim[lastprocesscount / XCount] + CorX_Y_Dim[lastprocesscount];
                SumY_YDim[lastprocesscount / XCount] = SumY_YDim[lastprocesscount / XCount] + CorY_Y_Dim[lastprocesscount];

                char buf[256];
                std::snprintf(
                    buf, sizeof(buf),
                    "%d %d %d %d %d %.2f %.2f %d %d",
                    lastprocesscount,
                    CorX_X_Dim[lastprocesscount], CorY_X_Dim[lastprocesscount],
                    CorX_Y_Dim[lastprocesscount], CorY_Y_Dim[lastprocesscount],
                    MatchratioX[lastprocesscount], MatchratioY[lastprocesscount],
                    CorXarray[lastprocesscount], CorYarray[lastprocesscount]
                );
                std::string matchmes(buf);
                LastCorArrayX[lastprocesscount] = CorXarray[lastprocesscount];
                LastCorArrayY[lastprocesscount] = CorYarray[lastprocesscount];
                if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim || LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                {
                    if (LastCorArrayX[lastprocesscount] > cutX - _cutmarginlim)
                        LastCorArrayX[lastprocesscount] = cutX - _cutmarginlim;
                    if (LastCorArrayX[lastprocesscount] < -cutX + _cutmarginlim)
                        LastCorArrayX[lastprocesscount] = -cutX + _cutmarginlim;
                    matchmes += " Xcor超 " + std::to_string(LastCorArrayX[lastprocesscount]);
                }
                if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim || LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                {
                    if (LastCorArrayY[lastprocesscount] > cutY - _cutmarginlim)
                        LastCorArrayY[lastprocesscount] = cutY - _cutmarginlim;
                    if (LastCorArrayY[lastprocesscount] < -cutY + _cutmarginlim)
                        LastCorArrayY[lastprocesscount] = -cutY + _cutmarginlim;
                    matchmes += " Ycor超 " + std::to_string(LastCorArrayY[lastprocesscount]);
                }

                /////////////////////////////////// 重设临近偏移量，判断越界
                if (enableXmatch && enableYmatch)
                {
                    LastCorArrayX[lastprocesscount - 1] = CorXarray[lastprocesscount - 1];
                    LastCorArrayY[lastprocesscount - 1] = CorYarray[lastprocesscount - 1];
                    LastCorArrayX[lastprocesscount - XCount] = CorXarray[lastprocesscount - XCount];
                    LastCorArrayY[lastprocesscount - XCount] = CorYarray[lastprocesscount - XCount];

                    if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim ||
                        LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                    {
                        if (LastCorArrayX[lastprocesscount - 1] > cutX - _cutmarginlim)
                            LastCorArrayX[lastprocesscount - 1] = cutX - _cutmarginlim;
                        if (LastCorArrayX[lastprocesscount - 1] < -cutX + _cutmarginlim)
                            LastCorArrayX[lastprocesscount - 1] = -cutX + _cutmarginlim;
                    }
                    if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim ||
                        LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                    {
                        if (LastCorArrayY[lastprocesscount - 1] > cutY - _cutmarginlim)
                            LastCorArrayY[lastprocesscount - 1] = cutY - _cutmarginlim;
                        if (LastCorArrayY[lastprocesscount - 1] < -cutY + _cutmarginlim)
                            LastCorArrayY[lastprocesscount - 1] = -cutY + _cutmarginlim;
                    }

                    if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim ||
                        LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                    {
                        if (LastCorArrayX[lastprocesscount - XCount] > cutX - _cutmarginlim)
                            LastCorArrayX[lastprocesscount - XCount] = cutX - _cutmarginlim;
                        if (LastCorArrayX[lastprocesscount - XCount] < -cutX + _cutmarginlim)
                            LastCorArrayX[lastprocesscount - XCount] = -cutX + _cutmarginlim;
                    }
                    if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim ||
                        LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                    {
                        if (LastCorArrayY[lastprocesscount - XCount] > cutY - _cutmarginlim)
                            LastCorArrayY[lastprocesscount - XCount] = cutY - _cutmarginlim;
                        if (LastCorArrayY[lastprocesscount - XCount] < -cutY + _cutmarginlim)
                            LastCorArrayY[lastprocesscount - XCount] = -cutY + _cutmarginlim;
                    }

                }

                if (Match && MatchPrint) {
                    std::cout << matchmes << '\n';
                }
            }

        }
    }


}