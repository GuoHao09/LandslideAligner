#define _UNICODE
#define UNICODE
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shlwapi.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <wctype.h>

#include "align_core.h"

/* Control IDs */
#define ID_BTN_IMPORT_FILES  101
#define ID_BTN_IMPORT_DIR    102
#define ID_BTN_CLEAR_LIST    103
#define ID_LIST_FILES        104
#define ID_BTN_SET_REF       105
#define ID_BTN_MOVE_UP       106
#define ID_BTN_MOVE_DN       107
#define ID_BTN_REMOVE        108
#define ID_BTN_OPEN_PROJECT  109
#define ID_BTN_SAVE_PROJECT  110

#define ID_DRAW_PAN          201
#define ID_DRAW_SUBJECT      202
#define ID_DRAW_SENSOR       203
#define ID_DRAW_SCENE        204
#define ID_DRAW_ROI          205
#define ID_BTN_DEF_BOXES     206
#define ID_BTN_CLR_MASKS     207
#define ID_BTN_AUTO_ROI      208
#define ID_SHAPE_RECT        210
#define ID_SHAPE_POLY        211
#define ID_BTN_UNDO_MASK     212

#define ID_COMBO_MODE        301
#define ID_EDIT_F            302
#define ID_EDIT_K1           303
#define ID_EDIT_K2           304
#define ID_EDIT_OUT          305
#define ID_BTN_BROWSE_OUT    306
#define ID_COMBO_FMT         307
#define ID_CHK_ROI           308
#define ID_CHK_FULL          309
#define ID_CHK_ANA           310
#define ID_BTN_REPORT_SETTINGS 311

#define ID_BTN_RUN           401
#define ID_BTN_OPEN_OUT      402
#define ID_BTN_QUALITY       403
#define ID_BTN_REPORT        404

#define ID_REPORT_ENABLED   801
#define ID_REPORT_UNIT      802
#define ID_CAL_PIXELS       803
#define ID_CAL_LENGTH       804
#define ID_CAL_PICK         805

#define ID_VIEW_RAW          501
#define ID_VIEW_ALIGNED      502
#define ID_VIEW_ANA          503
#define ID_BTN_BLINK         504
#define ID_SLIDER_FRAME      505
#define ID_BTN_FIT           506
#define ID_BTN_100           507

#define ID_STATUS_TXT        601
#define ID_PROGRESS          602
#define ID_EDIT_LOG          603
#define ID_QUALITY_TEXT      701

#define TIMER_BLINK          901

#define WM_APP_PROGRESS      (WM_APP + 1)
#define WM_APP_LOG           (WM_APP + 2)
#define WM_APP_DONE          (WM_APP + 3)

#define MAX_IMAGES           256

typedef enum {
    SHAPE_RECT = 0,
    SHAPE_POLY = 1
} ShapeMode;

typedef enum {
    DRAW_PAN = 0,
    DRAW_SUBJECT,
    DRAW_SENSOR,
    DRAW_SCENE,
    DRAW_ROI,
    DRAW_CALIBRATION
} DrawMode;

typedef enum {
    VIEW_RAW = 0,
    VIEW_ALIGNED,
    VIEW_ANAGLYPH
} ViewMode;

typedef struct {
    HWND hwnd;
    HWND canvas;
    HFONT font_ui;
    HFONT font_bold;
    HFONT font_log;

    /* Controls */
    HWND h_list, h_lbl_frame, h_slider, h_prog, h_status, h_log;
    HWND h_combo_mode, h_edit_f, h_edit_k1, h_edit_k2, h_edit_out, h_combo_fmt;
    HWND h_chk_roi, h_chk_full, h_chk_ana, h_btn_run, h_btn_open;
    HWND h_btn_quality, h_btn_open_project, h_btn_save_project;
    HWND h_btn_report;
    HWND h_btn_view_raw, h_btn_view_aligned, h_btn_view_ana, h_btn_blink;
    HWND h_shape_btns[2];
    HWND h_draw_btns[5];

    /* Sequence state */
    int n_images;
    wchar_t *img_paths[MAX_IMAGES];
    AlignPreviewImg raw_cache[MAX_IMAGES];
    int ref_index;
    int cur_index;
    int orig_w, orig_h;
    int export_displacement, displacement_unit;
    double calibration_pixel_length, calibration_physical_length;

    /* Regions (in original image coords) */
    int has_subject;
    AlignPolygon subject_poly;
    int n_sensor;
    AlignPolygon sensor_polys[ALIGN_MAX_MASKS];
    int n_scene;
    AlignPolygon scene_polys[ALIGN_MAX_MASKS];
    int mask_hist[ALIGN_MAX_MASKS * 2]; /* 0 = sensor, 1 = scene */
    int n_mask_hist;
    int has_roi;
    AlignBox roi_box;

    /* Result state */
    int has_result;
    int quality_current;
    AlignResultC result;
    AlignPreviewImg ana_cache[MAX_IMAGES];

    /* Cached BGR DIB for fast 60fps repaint during polygon hover */
    unsigned char *dib_cache;
    int dib_w, dib_h;
    int dib_stride;
    const unsigned char *dib_src_ptr;

    /* Canvas view state */
    ShapeMode shape_mode;
    DrawMode draw_mode;
    ViewMode view_mode;
    int blinking;
    double zoom;
    double pan_x, pan_y;
    int dragging_pan;
    int dragging_box;
    int poly_active;
    AlignPolygon poly_draft;
    POINT poly_hover;
    int poly_snap_close;
    POINT drag_start;
    POINT drag_cur;

    /* Worker state */
    HANDLE worker;
    volatile LONG cancel_flag;
    int running;
} AppState;

static AppState g_app;
static void refresh_file_list(void);
static void canvas_fit_to_window(void);
static void append_log(const wchar_t *line);
static void clear_result_state(void);
static void clear_all_images(void);
static HWND make_ctrl(const wchar_t *cls, const wchar_t *txt, DWORD style, int x, int y, int w, int h, HWND parent, int id, HFONT font);

static void reset_calibration(void) {
    g_app.displacement_unit = 0;
    g_app.calibration_pixel_length = 0;
    g_app.calibration_physical_length = 0;
}

static void invalidate_quality(void) {
    g_app.quality_current = 0;
    if (g_app.h_btn_quality) EnableWindow(g_app.h_btn_quality, FALSE);
}

static int read_positive_length(HWND dialog, int id, double *value) {
    wchar_t text[128], *end;
    GetDlgItemTextW(dialog, id, text, 128);
    *value = wcstod(text, &end);
    if (end == text) return 0;
    while (iswspace(*end)) ++end;
    return !*end && isfinite(*value) && *value > 0 && *value <= 1e12;
}

static void update_calibration_controls(HWND dialog) {
    int enabled = IsDlgButtonChecked(dialog, ID_REPORT_ENABLED) == BST_CHECKED;
    int physical = enabled && SendDlgItemMessageW(dialog, ID_REPORT_UNIT, CB_GETCURSEL, 0, 0) != 0;
    EnableWindow(GetDlgItem(dialog, ID_REPORT_UNIT), enabled);
    EnableWindow(GetDlgItem(dialog, ID_CAL_PIXELS), physical);
    EnableWindow(GetDlgItem(dialog, ID_CAL_LENGTH), physical);
}

static LRESULT CALLBACK ReportSettingsProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_COMMAND) {
        int id = LOWORD(wp);
        if (id == ID_REPORT_UNIT || id == ID_REPORT_ENABLED) {
            update_calibration_controls(hwnd);
        } else if (id == IDOK) {
            int enabled = IsDlgButtonChecked(hwnd, ID_REPORT_ENABLED) == BST_CHECKED;
            int unit = (int)SendDlgItemMessageW(hwnd, ID_REPORT_UNIT, CB_GETCURSEL, 0, 0);
            double pixels = g_app.calibration_pixel_length, length = g_app.calibration_physical_length;
            if (enabled && unit != 0 &&
                (!read_positive_length(hwnd, ID_CAL_PIXELS, &pixels) ||
                 !read_positive_length(hwnd, ID_CAL_LENGTH, &length) || !isfinite(length / pixels) || length / pixels <= 0)) {
                MessageBoxW(hwnd, L"请选择物理单位，并填写大于零的物体像素长度与实际长度。", L"标定无效", MB_ICONWARNING);
                return 0;
            }
            g_app.export_displacement = enabled;
            g_app.displacement_unit = unit;
            g_app.calibration_pixel_length = pixels;
            g_app.calibration_physical_length = length;
            invalidate_quality();
            DestroyWindow(hwnd);
        } else if (id == IDCANCEL) {
            DestroyWindow(hwnd);
        } else if (id == ID_CAL_PICK && g_app.has_result) {
            g_app.export_displacement = IsDlgButtonChecked(hwnd, ID_REPORT_ENABLED) == BST_CHECKED;
            g_app.displacement_unit = (int)SendDlgItemMessageW(hwnd, ID_REPORT_UNIT, CB_GETCURSEL, 0, 0);
            double length;
            if (read_positive_length(hwnd, ID_CAL_LENGTH, &length)) g_app.calibration_physical_length = length;
            g_app.draw_mode = DRAW_CALIBRATION;
            g_app.view_mode = VIEW_ALIGNED;
            g_app.cur_index = g_app.result.ref_index;
            g_app.blinking = 0;
            KillTimer(g_app.hwnd, TIMER_BLINK);
            SetWindowTextW(g_app.h_btn_blink, L"轮播");
            CheckRadioButton(g_app.hwnd, ID_VIEW_RAW, ID_VIEW_ANA, ID_VIEW_ALIGNED);
            refresh_file_list();
            canvas_fit_to_window();
            SetWindowTextW(g_app.h_status, L"标定物体：在对齐参考图拖拽两个端点");
            DestroyWindow(hwnd);
        }
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void show_report_settings(HWND owner) {
    const wchar_t *cls = L"LandslideReportSettings";
    WNDCLASSW wc = {0};
    wc.lpfnWndProc = ReportSettingsProc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    wc.lpszClassName = cls;
    RegisterClassW(&wc);
    RECT rect;
    GetWindowRect(owner, &rect);
    HWND dialog = CreateWindowExW(WS_EX_DLGMODALFRAME, cls, L"位移报告与物体标定",
        WS_CAPTION | WS_SYSMENU, rect.left + 120, rect.top + 120, 490, 290, owner, NULL, wc.hInstance, NULL);
    if (!dialog) return;
    make_ctrl(L"BUTTON", L"导出位移测量报告 (HTML / CSV / JSON)", BS_AUTOCHECKBOX | WS_TABSTOP,
        16, 15, 440, 24, dialog, ID_REPORT_ENABLED, g_app.font_ui);
    CheckDlgButton(dialog, ID_REPORT_ENABLED, g_app.export_displacement ? BST_CHECKED : BST_UNCHECKED);
    make_ctrl(L"STATIC", L"位移单位：", 0, 16, 55, 195, 22, dialog, 0, g_app.font_ui);
    HWND combo = make_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 218, 51, 235, 120,
        dialog, ID_REPORT_UNIT, g_app.font_ui);
    const wchar_t *unit_names[] = {L"px", L"mm", L"cm", L"m"};
    for (int i = 0; i < 4; ++i) SendMessageW(combo, CB_ADDSTRING, 0, (LPARAM)unit_names[i]);
    SendMessageW(combo, CB_SETCURSEL, g_app.displacement_unit, 0);
    make_ctrl(L"STATIC", L"对齐参考图物体长度 (px)：", 0, 16, 90, 200, 24, dialog, 0, g_app.font_ui);
    make_ctrl(L"STATIC", L"物体实际长度 (所选单位)：", 0, 16, 125, 200, 24, dialog, 0, g_app.font_ui);
    wchar_t value[64];
    swprintf(value, 64, L"%.12g", g_app.calibration_pixel_length);
    make_ctrl(L"EDIT", value, WS_BORDER | ES_AUTOHSCROLL | WS_TABSTOP, 218, 86, 235, 25,
        dialog, ID_CAL_PIXELS, g_app.font_ui);
    swprintf(value, 64, L"%.12g", g_app.calibration_physical_length);
    make_ctrl(L"EDIT", value, WS_BORDER | ES_AUTOHSCROLL | WS_TABSTOP, 218, 121, 235, 25,
        dialog, ID_CAL_LENGTH, g_app.font_ui);
    HWND pick = make_ctrl(L"BUTTON", L"拾取标定物体端点...", WS_TABSTOP, 218, 157, 235, 28,
        dialog, ID_CAL_PICK, g_app.font_ui);
    EnableWindow(pick, g_app.has_result && g_app.result.preview_roi != NULL);
    make_ctrl(L"BUTTON", L"确定", BS_DEFPUSHBUTTON | WS_TABSTOP, 270, 204, 86, 28, dialog, IDOK, g_app.font_ui);
    make_ctrl(L"BUTTON", L"取消", WS_TABSTOP, 367, 204, 86, 28, dialog, IDCANCEL, g_app.font_ui);
    update_calibration_controls(dialog);
    EnableWindow(owner, FALSE);
    ShowWindow(dialog, SW_SHOW);
    MSG message;
    while (IsWindow(dialog) && GetMessageW(&message, NULL, 0, 0) > 0) {
        if (!IsDialogMessageW(dialog, &message)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
    EnableWindow(owner, TRUE);
    SetActiveWindow(owner);
}

static void project_write_int(const wchar_t *file, const wchar_t *section, const wchar_t *key, int value) {
    wchar_t text[32];
    swprintf(text, 32, L"%d", value);
    WritePrivateProfileStringW(section, key, text, file);
}

static void project_write_double(const wchar_t *file, const wchar_t *section, const wchar_t *key, double value) {
    wchar_t text[64];
    swprintf(text, 64, L"%.17g", value);
    WritePrivateProfileStringW(section, key, text, file);
}

static void project_write_polygon(const wchar_t *file, const wchar_t *section, const AlignPolygon *poly) {
    project_write_int(file, section, L"Count", poly ? poly->n_pts : 0);
    if (!poly) return;
    for (int i = 0; i < poly->n_pts; ++i) {
        wchar_t key[32], value[64];
        swprintf(key, 32, L"Point%d", i);
        swprintf(value, 64, L"%d,%d", poly->pts[i].x, poly->pts[i].y);
        WritePrivateProfileStringW(section, key, value, file);
    }
}

static int project_read_polygon(const wchar_t *file, const wchar_t *section, int w, int h, AlignPolygon *poly) {
    wchar_t text[64], key[32];
    AlignPolygon candidate = {0};
    GetPrivateProfileStringW(section, L"Count", L"0", text, 64, file);
    int count = _wtoi(text);
    if (count < 0 || count > ALIGN_MAX_POLY_PTS) return 0;
    for (int i = 0; i < count; ++i) {
        int x, y;
        swprintf(key, 32, L"Point%d", i);
        GetPrivateProfileStringW(section, key, L"", text, 64, file);
        if (swscanf(text, L"%d,%d", &x, &y) != 2 || x < 0 || y < 0 || x >= w || y >= h) return 0;
        candidate.pts[i].x = x;
        candidate.pts[i].y = y;
    }
    candidate.n_pts = count;
    if (count > 0 && !align_normalize_polygon(&candidate, w, h, poly)) return 0;
    if (count == 0) memset(poly, 0, sizeof(*poly));
    return 1;
}

static void save_project(HWND hwnd) {
    if (g_app.n_images < 2) {
        MessageBoxW(hwnd, L"请先导入至少两张图像。", L"保存项目", MB_ICONINFORMATION);
        return;
    }
    wchar_t path[32768] = L"alignment_project.laproj";
    OPENFILENAMEW ofn = {0};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"LandslideAligner project (*.laproj)\0*.laproj\0All files (*.*)\0*.*\0";
    ofn.lpstrDefExt = L"laproj";
    ofn.lpstrFile = path;
    ofn.nMaxFile = 32768;
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
    if (!GetSaveFileNameW(&ofn)) return;

    wchar_t target[32768];
    wcsncpy(target, path, 32767);
    target[32767] = L'\0';
    if (wcslen(path) + 4 >= 32768) {
        MessageBoxW(hwnd, L"项目路径过长。", L"保存项目失败", MB_ICONERROR);
        return;
    }
    wcscat(path, L".tmp");
    HANDLE project_handle = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    WORD unicode_bom = 0xFEFF;
    DWORD bytes_written = 0;
    if (project_handle == INVALID_HANDLE_VALUE || !WriteFile(project_handle, &unicode_bom, sizeof(unicode_bom), &bytes_written, NULL) || bytes_written != sizeof(unicode_bom)) {
        if (project_handle != INVALID_HANDLE_VALUE) CloseHandle(project_handle);
        DeleteFileW(path);
        MessageBoxW(hwnd, L"无法创建项目文件。", L"保存项目失败", MB_ICONERROR);
        return;
    }
    CloseHandle(project_handle);
    WritePrivateProfileStringW(L"Project", L"Format", L"LandslideAlignerWin32", path);
    project_write_int(path, L"Project", L"Version", 1);
    project_write_int(path, L"Project", L"ImageCount", g_app.n_images);
    project_write_int(path, L"Project", L"Reference", g_app.ref_index);
    for (int i = 0; i < g_app.n_images; ++i) {
        wchar_t key[32];
        swprintf(key, 32, L"Image%d", i);
        WritePrivateProfileStringW(L"Images", key, g_app.img_paths[i], path);
    }
    project_write_int(path, L"Settings", L"Mode", (int)SendMessageW(g_app.h_combo_mode, CB_GETCURSEL, 0, 0));
    wchar_t text[1024];
    GetWindowTextW(g_app.h_edit_out, text, 1024);
    WritePrivateProfileStringW(L"Settings", L"OutputDir", text, path);
    GetWindowTextW(g_app.h_edit_f, text, 64); project_write_double(path, L"Settings", L"F", _wtof(text));
    GetWindowTextW(g_app.h_edit_k1, text, 64); project_write_double(path, L"Settings", L"K1", _wtof(text));
    GetWindowTextW(g_app.h_edit_k2, text, 64); project_write_double(path, L"Settings", L"K2", _wtof(text));
    project_write_int(path, L"Settings", L"Format", (int)SendMessageW(g_app.h_combo_fmt, CB_GETCURSEL, 0, 0));
    project_write_int(path, L"Settings", L"ExportRoi", (int)SendMessageW(g_app.h_chk_roi, BM_GETCHECK, 0, 0));
    project_write_int(path, L"Settings", L"ExportFull", (int)SendMessageW(g_app.h_chk_full, BM_GETCHECK, 0, 0));
    project_write_int(path, L"Settings", L"ExportAnaglyph", (int)SendMessageW(g_app.h_chk_ana, BM_GETCHECK, 0, 0));
    project_write_int(path, L"Settings", L"ExportDisplacement", g_app.export_displacement);
    project_write_int(path, L"Settings", L"DisplacementUnit", g_app.displacement_unit);
    project_write_double(path, L"Settings", L"CalibrationPixels", g_app.calibration_pixel_length);
    project_write_double(path, L"Settings", L"CalibrationLength", g_app.calibration_physical_length);
    project_write_int(path, L"Regions", L"HasSubject", g_app.has_subject);
    project_write_polygon(path, L"Subject", g_app.has_subject ? &g_app.subject_poly : NULL);
    project_write_int(path, L"Regions", L"SensorCount", g_app.n_sensor);
    project_write_int(path, L"Regions", L"SceneCount", g_app.n_scene);
    for (int i = 0; i < g_app.n_sensor; ++i) {
        wchar_t section[32]; swprintf(section, 32, L"Sensor%d", i);
        project_write_polygon(path, section, &g_app.sensor_polys[i]);
    }
    for (int i = 0; i < g_app.n_scene; ++i) {
        wchar_t section[32]; swprintf(section, 32, L"Scene%d", i);
        project_write_polygon(path, section, &g_app.scene_polys[i]);
    }
    project_write_int(path, L"ROI", L"Enabled", g_app.has_roi);
    project_write_int(path, L"ROI", L"X1", g_app.roi_box.x1);
    project_write_int(path, L"ROI", L"Y1", g_app.roi_box.y1);
    project_write_int(path, L"ROI", L"X2", g_app.roi_box.x2);
    project_write_int(path, L"ROI", L"Y2", g_app.roi_box.y2);
    if (!WritePrivateProfileStringW(NULL, NULL, NULL, path) ||
        !MoveFileExW(path, target, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(path);
        MessageBoxW(hwnd, L"项目文件无法写入。", L"保存项目失败", MB_ICONERROR);
        return;
    }
    append_log(L"项目已保存。");
}

static void open_project(HWND hwnd) {
    wchar_t path[32768] = L"";
    OPENFILENAMEW ofn = {0};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"LandslideAligner project (*.laproj)\0*.laproj\0All files (*.*)\0*.*\0";
    ofn.lpstrFile = path;
    ofn.nMaxFile = 32768;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    if (!GetOpenFileNameW(&ofn)) return;

    wchar_t text[1024], key[32];
    GetPrivateProfileStringW(L"Project", L"Format", L"", text, 1024, path);
    int count = GetPrivateProfileIntW(L"Project", L"ImageCount", 0, path);
    int ref = GetPrivateProfileIntW(L"Project", L"Reference", -1, path);
    int version = GetPrivateProfileIntW(L"Project", L"Version", 0, path);
    if (wcscmp(text, L"LandslideAlignerWin32") || version != 1 || count < 2 || count > MAX_IMAGES || ref < 0 || ref >= count) {
        MessageBoxW(hwnd, L"项目格式或版本无效。", L"打开项目失败", MB_ICONERROR);
        return;
    }
    wchar_t *paths[MAX_IMAGES] = {0};
    int width = 0, height = 0, valid = 1;
    for (int i = 0; i < count; ++i) {
        swprintf(key, 32, L"Image%d", i);
        GetPrivateProfileStringW(L"Images", key, L"", text, 1024, path);
        paths[i] = _wcsdup(text);
        if (!paths[i]) { valid = 0; break; }
        DWORD attr = GetFileAttributesW(text);
        int iw = 0, ih = 0;
        AlignPreviewImg probe = {0};
        if (!text[0] || attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY) ||
            align_load_preview_rgb_w(text, 1400, &iw, &ih, &probe) != 0 ||
            (i > 0 && (iw != width || ih != height))) {
            align_free_preview(&probe);
            valid = 0;
            break;
        }
        align_free_preview(&probe);
        if (i == 0) { width = iw; height = ih; }
    }
    AlignPolygon subject = {0}, sensors[ALIGN_MAX_MASKS] = {0}, scenes[ALIGN_MAX_MASKS] = {0};
    int has_subject = GetPrivateProfileIntW(L"Regions", L"HasSubject", 0, path);
    int ns = GetPrivateProfileIntW(L"Regions", L"SensorCount", 0, path);
    int nc = GetPrivateProfileIntW(L"Regions", L"SceneCount", 0, path);
    if (ns < 0 || ns > ALIGN_MAX_MASKS || nc < 0 || nc > ALIGN_MAX_MASKS) valid = 0;
    if (valid && has_subject) valid = project_read_polygon(path, L"Subject", width, height, &subject) && subject.n_pts >= 3;
    for (int i = 0; valid && i < ns; ++i) {
        wchar_t section[32]; swprintf(section, 32, L"Sensor%d", i);
        valid = project_read_polygon(path, section, width, height, &sensors[i]) && sensors[i].n_pts >= 3;
    }
    for (int i = 0; valid && i < nc; ++i) {
        wchar_t section[32]; swprintf(section, 32, L"Scene%d", i);
        valid = project_read_polygon(path, section, width, height, &scenes[i]) && scenes[i].n_pts >= 3;
    }
    AlignBox roi = {
        GetPrivateProfileIntW(L"ROI", L"X1", 0, path), GetPrivateProfileIntW(L"ROI", L"Y1", 0, path),
        GetPrivateProfileIntW(L"ROI", L"X2", width, path), GetPrivateProfileIntW(L"ROI", L"Y2", height, path)
    };
    int has_roi = GetPrivateProfileIntW(L"ROI", L"Enabled", 0, path);
    if (has_roi && (roi.x1 < 0 || roi.y1 < 0 || roi.x2 > width || roi.y2 > height || roi.x2 <= roi.x1 || roi.y2 <= roi.y1)) valid = 0;
    if (!valid) {
        for (int i = 0; i < count; ++i) free(paths[i]);
        MessageBoxW(hwnd, L"项目包含缺失、无法读取或无效的图像/区域数据，当前会话已保留。", L"打开项目失败", MB_ICONERROR);
        return;
    }

    clear_all_images();
    for (int i = 0; i < count; ++i) {
        g_app.img_paths[i] = paths[i];
    }
    g_app.n_images = count; g_app.ref_index = ref; g_app.cur_index = ref;
    g_app.orig_w = width; g_app.orig_h = height;
    g_app.has_subject = has_subject; g_app.subject_poly = subject;
    g_app.n_sensor = ns; g_app.n_scene = nc;
    memcpy(g_app.sensor_polys, sensors, sizeof(sensors));
    memcpy(g_app.scene_polys, scenes, sizeof(scenes));
    g_app.n_mask_hist = 0;
    for (int i = 0; i < ns; ++i) g_app.mask_hist[g_app.n_mask_hist++] = 0;
    for (int i = 0; i < nc; ++i) g_app.mask_hist[g_app.n_mask_hist++] = 1;
    g_app.has_roi = has_roi; g_app.roi_box = roi;
    int mode = GetPrivateProfileIntW(L"Settings", L"Mode", 0, path);
    int format = GetPrivateProfileIntW(L"Settings", L"Format", 0, path);
    SendMessageW(g_app.h_combo_mode, CB_SETCURSEL, mode == 1 ? 1 : 0, 0);
    SendMessageW(g_app.h_combo_fmt, CB_SETCURSEL, format < 0 ? 0 : (format > 2 ? 2 : format), 0);
    SendMessageW(g_app.h_chk_roi, BM_SETCHECK, GetPrivateProfileIntW(L"Settings", L"ExportRoi", BST_CHECKED, path), 0);
    SendMessageW(g_app.h_chk_full, BM_SETCHECK, GetPrivateProfileIntW(L"Settings", L"ExportFull", BST_CHECKED, path), 0);
    SendMessageW(g_app.h_chk_ana, BM_SETCHECK, GetPrivateProfileIntW(L"Settings", L"ExportAnaglyph", BST_CHECKED, path), 0);
    GetPrivateProfileStringW(L"Settings", L"OutputDir", L"", text, 1024, path); SetWindowTextW(g_app.h_edit_out, text);
    GetPrivateProfileStringW(L"Settings", L"F", L"0", text, 64, path); SetWindowTextW(g_app.h_edit_f, text);
    GetPrivateProfileStringW(L"Settings", L"K1", L"-0.09", text, 64, path); SetWindowTextW(g_app.h_edit_k1, text);
    GetPrivateProfileStringW(L"Settings", L"K2", L"0.005", text, 64, path); SetWindowTextW(g_app.h_edit_k2, text);
    g_app.export_displacement = GetPrivateProfileIntW(L"Settings", L"ExportDisplacement", 1, path) != 0;
    int unit = GetPrivateProfileIntW(L"Settings", L"DisplacementUnit", 0, path);
    g_app.displacement_unit = unit >= 0 && unit <= 3 ? unit : 0;
    GetPrivateProfileStringW(L"Settings", L"CalibrationPixels", L"0", text, 64, path);
    g_app.calibration_pixel_length = _wtof(text);
    GetPrivateProfileStringW(L"Settings", L"CalibrationLength", L"0", text, 64, path);
    g_app.calibration_physical_length = _wtof(text);
    clear_result_state();
    refresh_file_list();
    g_app.view_mode = VIEW_RAW; CheckRadioButton(hwnd, ID_VIEW_RAW, ID_VIEW_ANA, ID_VIEW_RAW);
    InvalidateRect(g_app.canvas, NULL, FALSE); canvas_fit_to_window();
    append_log(L"项目已恢复。");
}

static LRESULT CALLBACK QualityDialogProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_SIZE) {
        HWND edit = GetDlgItem(hwnd, ID_QUALITY_TEXT);
        if (edit) MoveWindow(edit, 10, 10, LOWORD(lp) - 20, HIWORD(lp) - 20, TRUE);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void show_quality_diagnostics(HWND owner) {
    if (!g_app.has_result || !g_app.quality_current) return;
    int is_2d = g_app.result.mode_used == ALIGN_MODE_2D_HOMOGRAPHY;
    int counts[MAX_IMAGES], n_counts = 0;
    for (int i = 0; i < g_app.n_images; ++i)
        if (i != g_app.ref_index) counts[n_counts++] = g_app.result.quality_obs[i];
    for (int i = 0; i < n_counts; ++i)
        for (int j = i + 1; j < n_counts; ++j)
            if (counts[j] < counts[i]) { int t = counts[i]; counts[i] = counts[j]; counts[j] = t; }
    double median_count = n_counts ? (n_counts % 2 ? counts[n_counts / 2] : (counts[n_counts / 2 - 1] + counts[n_counts / 2]) * 0.5) : 0.0;
    size_t cap = (size_t)g_app.n_images * 384 + 256;
    wchar_t *report = (wchar_t *)calloc(cap, sizeof(wchar_t));
    if (!report) return;
    wcscpy(report, is_2d ? L"图像 | 内点/匹配数 | 内点比例 | 中位误差(px) | RMSE(px) | 诊断\r\n" : L"图像 | 观测数 | 中位误差(px) | RMSE(px) | 诊断\r\n");
    for (int i = 0; i < g_app.n_images; ++i) {
        int obs = g_app.result.quality_obs[i];
        double med = g_app.result.quality_med_px[i], rmse = g_app.result.quality_rmse_px[i];
        wchar_t row[384], reason[192] = L"";
        int attention = i == g_app.ref_index ? -1 : 0;
        if (attention < 0) wcscpy(reason, L"参考帧");
        if (is_2d) {
            double ratio = g_app.result.quality_inlier_ratio[i];
            if (attention == 0) {
                if (obs < 30) { wcscat(reason, L"内点少于30; "); attention = 1; }
                if (ratio < 0.35) { wcscat(reason, L"内点比例低于35%; "); attention = 1; }
                if (med > 2.5) { wcscat(reason, L"中位误差高于2.5 px; "); attention = 1; }
            }
            swprintf(row, 384, L"%ls | %d / %d | %.1f%% | %.3f | %.3f | %ls%ls\r\n",
                PathFindFileNameW(g_app.img_paths[i]), obs, g_app.result.quality_matches[i], ratio * 100.0,
                med, rmse, attention < 0 ? L"参考帧" : (attention ? L"建议复核: " : L"正常"), reason);
        } else {
            if (attention == 0) {
                if (med > 2.5) { wcscat(reason, L"中位误差高于2.5 px; "); attention = 1; }
                if (median_count > 0 && obs < median_count * 0.5) { wcscat(reason, L"观测数低于中位数一半; "); attention = 1; }
            }
            swprintf(row, 384, L"%ls | %d | %.3f | %.3f | %ls%ls\r\n",
                PathFindFileNameW(g_app.img_paths[i]), obs, med, rmse,
                attention < 0 ? L"参考帧" : (attention ? L"建议复核: " : L"正常"), reason);
        }
        if (wcslen(report) + wcslen(row) + 1 < cap) wcscat(report, row);
    }
    static const wchar_t class_name[] = L"LandslideAlignerQualityDialog";
    WNDCLASSW wc = {0};
    wc.lpfnWndProc = QualityDialogProc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = class_name;
    RegisterClassW(&wc);
    RECT owner_rect;
    GetWindowRect(owner, &owner_rect);
    HWND dialog = CreateWindowExW(WS_EX_DLGMODALFRAME, class_name, L"配准质量诊断",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        owner_rect.left + 40, owner_rect.top + 40, 980, 560, owner, NULL, GetModuleHandleW(NULL), NULL);
    if (dialog) {
        HWND edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", report,
            WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_READONLY,
            10, 10, 960, 520, dialog, (HMENU)ID_QUALITY_TEXT, GetModuleHandleW(NULL), NULL);
        SendMessageW(edit, WM_SETFONT, (WPARAM)g_app.font_log, TRUE);
        EnableWindow(owner, FALSE);
        SetForegroundWindow(dialog);
        MSG message;
        while (IsWindow(dialog)) {
            int result = GetMessageW(&message, NULL, 0, 0);
            if (result <= 0) {
                if (result == 0) PostQuitMessage((int)message.wParam);
                break;
            }
            if (!IsDialogMessageW(dialog, &message)) {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        EnableWindow(owner, TRUE);
        SetForegroundWindow(owner);
    }
    free(report);
}

static int cmp_natural_w(const wchar_t *a, const wchar_t *b) {
    while (*a && *b) {
        if (iswdigit(*a) && iswdigit(*b)) {
            unsigned long long na = 0, nb = 0;
            while (iswdigit(*a)) { na = na * 10 + (unsigned)(*a - L'0'); a++; }
            while (iswdigit(*b)) { nb = nb * 10 + (unsigned)(*b - L'0'); b++; }
            if (na != nb) return (na < nb) ? -1 : 1;
        } else {
            wchar_t ca = towlower(*a), cb = towlower(*b);
            if (ca != cb) return (ca < cb) ? -1 : 1;
            a++; b++;
        }
    }
    return (*a ? 1 : (*b ? -1 : 0));
}

static int cmp_path_ptr(const void *pa, const void *pb) {
    const wchar_t *a = *(const wchar_t *const *)pa;
    const wchar_t *b = *(const wchar_t *const *)pb;
    const wchar_t *na = PathFindFileNameW(a);
    const wchar_t *nb = PathFindFileNameW(b);
    return cmp_natural_w(na, nb);
}

static int is_supported_ext(const wchar_t *path) {
    const wchar_t *ext = PathFindExtensionW(path);
    if (!ext || !ext[0]) return 0;
    return (_wcsicmp(ext, L".jpg") == 0 || _wcsicmp(ext, L".jpeg") == 0 ||
            _wcsicmp(ext, L".png") == 0 || _wcsicmp(ext, L".tif") == 0 ||
            _wcsicmp(ext, L".tiff") == 0 || _wcsicmp(ext, L".bmp") == 0);
}

static void append_log(const wchar_t *line) {
    if (!g_app.h_log || !line) return;
    int len = GetWindowTextLengthW(g_app.h_log);
    SendMessageW(g_app.h_log, EM_SETSEL, len, len);
    SendMessageW(g_app.h_log, EM_REPLACESEL, FALSE, (LPARAM)line);
    SendMessageW(g_app.h_log, EM_REPLACESEL, FALSE, (LPARAM)L"\r\n");
    SendMessageW(g_app.h_log, EM_SCROLLCARET, 0, 0);
}

static void invalidate_dib_cache(void) {
    if (g_app.dib_cache) {
        free(g_app.dib_cache);
        g_app.dib_cache = NULL;
    }
    g_app.dib_w = 0;
    g_app.dib_h = 0;
    g_app.dib_stride = 0;
    g_app.dib_src_ptr = NULL;
}

static void clear_result_state(void) {
    invalidate_quality();
    invalidate_dib_cache();
    for (int i = 0; i < MAX_IMAGES; ++i) align_free_preview(&g_app.ana_cache[i]);
    if (g_app.has_result) {
        align_free_result(&g_app.result);
        g_app.has_result = 0;
    }
    EnableWindow(g_app.h_btn_view_aligned, FALSE);
    EnableWindow(g_app.h_btn_view_ana, FALSE);
    EnableWindow(g_app.h_btn_open, FALSE);
    EnableWindow(g_app.h_btn_report, FALSE);
}

static void cancel_active_polygon(int silent) {
    int had = g_app.poly_active;
    g_app.poly_active = 0;
    g_app.poly_draft.n_pts = 0;
    g_app.poly_snap_close = 0;
    if (had) {
        if (!silent) SetWindowTextW(g_app.h_status, L"已取消当前多边形绘制");
        if (g_app.canvas) InvalidateRect(g_app.canvas, NULL, FALSE);
    }
}

static void clear_all_images(void) {
    reset_calibration();
    cancel_active_polygon(1);
    invalidate_dib_cache();
    if (g_app.blinking) {
        KillTimer(g_app.hwnd, TIMER_BLINK);
        g_app.blinking = 0;
        SetWindowTextW(g_app.h_btn_blink, L"轮播");
    }
    for (int i = 0; i < g_app.n_images; ++i) {
        free(g_app.img_paths[i]);
        g_app.img_paths[i] = NULL;
        align_free_preview(&g_app.raw_cache[i]);
    }
    g_app.n_images = 0;
    g_app.ref_index = 0;
    g_app.cur_index = 0;
    g_app.orig_w = 0;
    g_app.orig_h = 0;
    clear_result_state();
}

static AlignPreviewImg *get_active_preview(int *out_logical_w, int *out_logical_h) {
    if (g_app.n_images <= 0) return NULL;
    int idx = g_app.cur_index;
    if (idx < 0 || idx >= g_app.n_images) idx = 0;

    if (g_app.view_mode == VIEW_ALIGNED && g_app.has_result && idx < g_app.result.n_frames) {
        if (out_logical_w) *out_logical_w = g_app.result.roi_crop.x2 - g_app.result.roi_crop.x1;
        if (out_logical_h) *out_logical_h = g_app.result.roi_crop.y2 - g_app.result.roi_crop.y1;
        return &g_app.result.preview_roi[idx];
    }
    if (g_app.view_mode == VIEW_ANAGLYPH && g_app.has_result && idx < g_app.result.n_frames) {
        AlignPreviewImg *ref = &g_app.result.preview_roi[g_app.result.ref_index];
        AlignPreviewImg *mov = &g_app.result.preview_roi[idx];
        AlignPreviewImg *ana = &g_app.ana_cache[idx];
        if (!ana->rgb && ref->rgb && mov->rgb && ref->width == mov->width && ref->height == mov->height) {
            int w = ref->width, h = ref->height;
            size_t npx = (size_t)w * (size_t)h;
            ana->rgb = (unsigned char *)malloc(npx * 3);
            ana->width = w; ana->height = h;
            for (size_t i = 0; i < npx; ++i) {
                unsigned char rg = (unsigned char)(0.299 * ref->rgb[3 * i] + 0.587 * ref->rgb[3 * i + 1] + 0.114 * ref->rgb[3 * i + 2]);
                unsigned char mg = (unsigned char)(0.299 * mov->rgb[3 * i] + 0.587 * mov->rgb[3 * i + 1] + 0.114 * mov->rgb[3 * i + 2]);
                ana->rgb[3 * i + 0] = rg;
                ana->rgb[3 * i + 1] = mg;
                ana->rgb[3 * i + 2] = mg;
            }
        }
        if (out_logical_w) *out_logical_w = g_app.result.roi_crop.x2 - g_app.result.roi_crop.x1;
        if (out_logical_h) *out_logical_h = g_app.result.roi_crop.y2 - g_app.result.roi_crop.y1;
        return ana->rgb ? ana : NULL;
    }

    if (!g_app.raw_cache[idx].rgb) {
        int ow = 0, oh = 0;
        align_load_preview_rgb_w(g_app.img_paths[idx], 1400, &ow, &oh, &g_app.raw_cache[idx]);
        if (g_app.orig_w == 0) { g_app.orig_w = ow; g_app.orig_h = oh; }
    }
    if (out_logical_w) *out_logical_w = g_app.orig_w;
    if (out_logical_h) *out_logical_h = g_app.orig_h;
    return g_app.raw_cache[idx].rgb ? &g_app.raw_cache[idx] : NULL;
}

static void canvas_fit_to_window(void) {
    RECT rc;
    GetClientRect(g_app.canvas, &rc);
    int cw = rc.right - rc.left;
    int ch = rc.bottom - rc.top;
    int lw = 0, lh = 0;
    AlignPreviewImg *img = get_active_preview(&lw, &lh);
    if (!img || cw < 10 || ch < 10) return;
    double zx = (double)(cw - 16) / img->width;
    double zy = (double)(ch - 16) / img->height;
    g_app.zoom = (zx < zy) ? zx : zy;
    if (g_app.zoom < 0.05) g_app.zoom = 0.05;
    g_app.pan_x = (cw - img->width * g_app.zoom) * 0.5;
    g_app.pan_y = (ch - img->height * g_app.zoom) * 0.5;
    InvalidateRect(g_app.canvas, NULL, FALSE);
}

static void update_frame_label(void) {
    wchar_t txt[256];
    if (g_app.n_images <= 0) {
        wcscpy(txt, L"0 / 0");
    } else {
        const wchar_t *nm = PathFindFileNameW(g_app.img_paths[g_app.cur_index]);
        swprintf(txt, 256, L"%d/%d  %ls%ls", g_app.cur_index + 1, g_app.n_images, nm,
                 (g_app.cur_index == g_app.ref_index) ? L" [参考]" : L"");
    }
    SetWindowTextW(g_app.h_lbl_frame, txt);
}

static void refresh_file_list(void) {
    SendMessageW(g_app.h_list, LB_RESETCONTENT, 0, 0);
    for (int i = 0; i < g_app.n_images; ++i) {
        wchar_t row[320];
        swprintf(row, 320, L"%d. %ls%ls", i + 1, PathFindFileNameW(g_app.img_paths[i]),
                 (i == g_app.ref_index) ? L" [参考帧]" : L"");
        SendMessageW(g_app.h_list, LB_ADDSTRING, 0, (LPARAM)row);
    }
    if (g_app.n_images > 0) {
        if (g_app.cur_index >= g_app.n_images) g_app.cur_index = g_app.n_images - 1;
        SendMessageW(g_app.h_list, LB_SETCURSEL, g_app.cur_index, 0);
        SendMessageW(g_app.h_slider, TBM_SETRANGE, TRUE, MAKELPARAM(0, g_app.n_images - 1));
        SendMessageW(g_app.h_slider, TBM_SETPOS, TRUE, g_app.cur_index);
    } else {
        SendMessageW(g_app.h_slider, TBM_SETRANGE, TRUE, MAKELPARAM(0, 0));
    }
    update_frame_label();
}

static void apply_default_boxes(int silent) {
    if (g_app.orig_w <= 0 || g_app.orig_h <= 0) return;
    invalidate_quality();
    cancel_active_polygon(1);
    AlignBox sub_b, sen_b[ALIGN_MAX_MASKS], scn_b[ALIGN_MAX_MASKS];
    int ns = 0, nc = 0;
    align_default_boxes(g_app.orig_w, g_app.orig_h, &sub_b, sen_b, &ns, scn_b, &nc);
    align_box_to_polygon(sub_b, &g_app.subject_poly);
    g_app.has_subject = 1;
    g_app.n_sensor = ns;
    g_app.n_scene = nc;
    g_app.n_mask_hist = 0;
    for (int i = 0; i < ns; ++i) {
        align_box_to_polygon(sen_b[i], &g_app.sensor_polys[i]);
        g_app.mask_hist[g_app.n_mask_hist++] = 0;
    }
    for (int i = 0; i < nc; ++i) {
        align_box_to_polygon(scn_b[i], &g_app.scene_polys[i]);
        g_app.mask_hist[g_app.n_mask_hist++] = 1;
    }
    g_app.has_roi = 0;
    if (!silent) append_log(L"已恢复默认滑坡主体区与屏蔽区域。");
    InvalidateRect(g_app.canvas, NULL, FALSE);
}

static void trim_line_w(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\r' || s[n - 1] == '\n' || s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[--n] = '\0';
    }
}

static int load_poly_file_w(const wchar_t *path, int w, int h) {
    if (!path || !path[0]) return 0;
    FILE *fp = _wfopen(path, L"rb");
    if (!fp) return -1;
    int got_sub = 0, got_sen = 0, got_scn = 0;
    AlignPolygon sub_p = {0};
    AlignPolygon sen_p[ALIGN_MAX_MASKS]; int n_sen = 0;
    AlignPolygon scn_p[ALIGN_MAX_MASKS]; int n_scn = 0;

    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        trim_line_w(line);
        if (!line[0] || line[0] == '#') continue;
        char *tok = strtok(line, " \t");
        if (!tok) continue;
        int kind = -1;
        if (_stricmp(tok, "subject") == 0) kind = 0;
        else if (_stricmp(tok, "sensor") == 0) kind = 1;
        else if (_stricmp(tok, "scene") == 0) kind = 2;
        else continue;

        AlignPolygon p = {0};
        while ((tok = strtok(NULL, " \t")) != NULL && p.n_pts < ALIGN_MAX_POLY_PTS) {
            int px = 0, py = 0;
            if (sscanf(tok, "%d,%d", &px, &py) == 2) {
                p.pts[p.n_pts].x = px;
                p.pts[p.n_pts].y = py;
                p.n_pts++;
            }
        }
        AlignPolygon norm;
        if (!align_normalize_polygon(&p, w, h, &norm)) continue;
        if (kind == 0) {
            sub_p = norm;
            got_sub = 1;
        } else if (kind == 1 && n_sen < ALIGN_MAX_MASKS) {
            sen_p[n_sen++] = norm;
            got_sen = 1;
        } else if (kind == 2 && n_scn < ALIGN_MAX_MASKS) {
            scn_p[n_scn++] = norm;
            got_scn = 1;
        }
    }
    fclose(fp);

    if (got_sub) {
        g_app.subject_poly = sub_p;
        g_app.has_subject = 1;
    }
    if (got_sen) {
        g_app.n_sensor = n_sen;
        for (int i = 0; i < n_sen; ++i) g_app.sensor_polys[i] = sen_p[i];
    }
    if (got_scn) {
        g_app.n_scene = n_scn;
        for (int i = 0; i < n_scn; ++i) g_app.scene_polys[i] = scn_p[i];
    }
    if (got_sen || got_scn) {
        g_app.n_mask_hist = 0;
        for (int i = 0; i < g_app.n_sensor; ++i) g_app.mask_hist[g_app.n_mask_hist++] = 0;
        for (int i = 0; i < g_app.n_scene; ++i) g_app.mask_hist[g_app.n_mask_hist++] = 1;
    }
    if (g_app.canvas) InvalidateRect(g_app.canvas, NULL, FALSE);
    return 0;
}

static void load_image_list(wchar_t **paths, int count, int append) {
    if (count <= 0) return;
    qsort(paths, (size_t)count, sizeof(wchar_t *), cmp_path_ptr);
    if (!append) clear_all_images();
    for (int i = 0; i < count && g_app.n_images < MAX_IMAGES; ++i) {
        int dup = 0;
        for (int j = 0; j < g_app.n_images; ++j) {
            if (_wcsicmp(g_app.img_paths[j], paths[i]) == 0) { dup = 1; break; }
        }
        if (!dup) {
            g_app.img_paths[g_app.n_images++] = _wcsdup(paths[i]);
        }
    }
    if (g_app.n_images > 0 && g_app.orig_w == 0) {
        int ow = 0, oh = 0;
        if (align_load_preview_rgb_w(g_app.img_paths[0], 1400, &ow, &oh, &g_app.raw_cache[0]) == 0) {
            g_app.orig_w = ow;
            g_app.orig_h = oh;
            apply_default_boxes(1);
            wchar_t cur_out[1024];
            GetWindowTextW(g_app.h_edit_out, cur_out, 1024);
            if (!cur_out[0]) {
                wchar_t def_out[1024];
                wcsncpy(def_out, g_app.img_paths[0], 1023);
                def_out[1023] = L'\0';
                PathRemoveFileSpecW(def_out);
                PathAppendW(def_out, L"aligned_c_output");
                SetWindowTextW(g_app.h_edit_out, def_out);
            }
        }
    }
    g_app.view_mode = VIEW_RAW;
    CheckRadioButton(g_app.hwnd, ID_VIEW_RAW, ID_VIEW_ANA, ID_VIEW_RAW);
    refresh_file_list();
    canvas_fit_to_window();
    wchar_t st[256];
    swprintf(st, 256, L"已导入 %d 张图像 (%dx%d)", g_app.n_images, g_app.orig_w, g_app.orig_h);
    SetWindowTextW(g_app.h_status, st);
    append_log(st);
}

static void load_folder_w(const wchar_t *folder, int append) {
    wchar_t pattern[1024];
    wcsncpy(pattern, folder, 1020);
    pattern[1020] = L'\0';
    PathAppendW(pattern, L"*.*");
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    if (hf == INVALID_HANDLE_VALUE) return;
    wchar_t *found[MAX_IMAGES];
    int nf = 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        wchar_t full[1024];
        wcsncpy(full, folder, 1020);
        full[1020] = L'\0';
        PathAppendW(full, fd.cFileName);
        if (is_supported_ext(full) && nf < MAX_IMAGES) {
            found[nf++] = _wcsdup(full);
        }
    } while (FindNextFileW(hf, &fd));
    FindClose(hf);
    if (nf > 0) load_image_list(found, nf, append);
    for (int i = 0; i < nf; ++i) free(found[i]);
}

/* ---------------- Canvas Drawing ---------------- */

static int is_poly_draw_active_mode(void) {
    return (g_app.shape_mode == SHAPE_POLY &&
            (g_app.draw_mode == DRAW_SUBJECT || g_app.draw_mode == DRAW_SENSOR || g_app.draw_mode == DRAW_SCENE) &&
            g_app.view_mode == VIEW_RAW &&
            g_app.cur_index == g_app.ref_index &&
            g_app.n_images > 0);
}

static COLORREF draw_mode_color(DrawMode m) {
    if (m == DRAW_SENSOR) return RGB(251, 140, 0);
    if (m == DRAW_SCENE) return RGB(142, 36, 170);
    if (m == DRAW_ROI) return RGB(46, 125, 50);
    return RGB(229, 57, 53);
}

static int cmp_double_q(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void alpha_fill_poly_bgra(
    unsigned char *bits, int cw, int ch,
    const POINT *pts, int n, COLORREF col, int alpha
) {
    if (!bits || !pts || n < 3 || cw <= 0 || ch <= 0 || alpha <= 0) return;
    int min_y = ch - 1, max_y = 0;
    for (int i = 0; i < n; ++i) {
        if (pts[i].y < min_y) min_y = pts[i].y;
        if (pts[i].y > max_y) max_y = pts[i].y;
    }
    if (min_y < 0) min_y = 0;
    if (max_y >= ch) max_y = ch - 1;
    if (min_y > max_y) return;

    int sb = GetBValue(col), sg = GetGValue(col), sr = GetRValue(col);
    int inv = 255 - alpha;
    double xs[ALIGN_MAX_POLY_PTS + 4];
    for (int y = min_y; y <= max_y; ++y) {
        double yf = (double)y + 0.5;
        int nx = 0;
        for (int i = 0, j = n - 1; i < n && nx < ALIGN_MAX_POLY_PTS + 4; j = i++) {
            double yi = (double)pts[i].y, yj = (double)pts[j].y;
            if ((yi <= yf && yj > yf) || (yj <= yf && yi > yf)) {
                double xi = (double)pts[i].x, xj = (double)pts[j].x;
                xs[nx++] = xi + (yf - yi) * (xj - xi) / (yj - yi);
            }
        }
        if (nx < 2) continue;
        qsort(xs, (size_t)nx, sizeof(double), cmp_double_q);
        unsigned char *row = bits + (size_t)y * (size_t)cw * 4;
        for (int k = 0; k + 1 < nx; k += 2) {
            int x0 = (int)ceil(xs[k]);
            int x1 = (int)floor(xs[k + 1]);
            if (x0 < 0) x0 = 0;
            if (x1 >= cw) x1 = cw - 1;
            for (int x = x0; x <= x1; ++x) {
                unsigned char *px = row + (size_t)x * 4;
                px[0] = (unsigned char)((px[0] * inv + sb * alpha) / 255);
                px[1] = (unsigned char)((px[1] * inv + sg * alpha) / 255);
                px[2] = (unsigned char)((px[2] * inv + sr * alpha) / 255);
            }
        }
    }
}

static void draw_label_pill(HDC hdc, int x, int y, COLORREF col, const wchar_t *label) {
    if (!label || !label[0]) return;
    HFONT oldf = (HFONT)SelectObject(hdc, g_app.font_bold);
    SIZE sz = {0};
    GetTextExtentPoint32W(hdc, label, (int)wcslen(label), &sz);
    RECT tr = {x + 3, y + 3, x + sz.cx + 11, y + sz.cy + 7};
    HBRUSH bg = CreateSolidBrush(col);
    FillRect(hdc, &tr, bg);
    DeleteObject(bg);
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(255, 255, 255));
    TextOutW(hdc, x + 7, y + 5, label, (int)wcslen(label));
    SelectObject(hdc, oldf);
}

static void draw_vertex_dot(HDC hdc, int x, int y, int r, COLORREF border, COLORREF fill) {
    HPEN pen = CreatePen(PS_SOLID, (r >= 6) ? 2 : 1, border);
    HBRUSH br = CreateSolidBrush(fill);
    HPEN oldp = (HPEN)SelectObject(hdc, pen);
    HBRUSH oldb = (HBRUSH)SelectObject(hdc, br);
    Ellipse(hdc, x - r, y - r, x + r + 1, y + r + 1);
    SelectObject(hdc, oldb);
    SelectObject(hdc, oldp);
    DeleteObject(br);
    DeleteObject(pen);
}

static void draw_box_overlay(HDC hdc, unsigned char *bits, int cw, int ch,
                             const AlignBox *b, int lw, int lh, int pw, int ph,
                             COLORREF col, int dashed, const wchar_t *label) {
    if (!b || lw <= 0 || lh <= 0) return;
    double sx = (double)pw / lw * g_app.zoom;
    double sy = (double)ph / lh * g_app.zoom;
    int x1 = (int)llround(g_app.pan_x + b->x1 * sx);
    int y1 = (int)llround(g_app.pan_y + b->y1 * sy);
    int x2 = (int)llround(g_app.pan_x + b->x2 * sx);
    int y2 = (int)llround(g_app.pan_y + b->y2 * sy);

    POINT pts[4] = {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
    GdiFlush();
    alpha_fill_poly_bgra(bits, cw, ch, pts, 4, col, 32);

    HPEN pen = CreatePen(dashed ? PS_DASH : PS_SOLID, 2, col);
    HPEN oldp = (HPEN)SelectObject(hdc, pen);
    HBRUSH oldb = (HBRUSH)SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, x1, y1, x2, y2);
    SelectObject(hdc, oldb);
    SelectObject(hdc, oldp);
    DeleteObject(pen);

    draw_label_pill(hdc, x1, y1, col, label);
}

static void draw_poly_overlay(HDC hdc, unsigned char *bits, int cw, int ch,
                              const AlignPolygon *p, int lw, int lh, int pw, int ph,
                              COLORREF col, const wchar_t *label) {
    if (!p || p->n_pts < 3 || lw <= 0 || lh <= 0) return;
    double sx = (double)pw / lw * g_app.zoom;
    double sy = (double)ph / lh * g_app.zoom;
    POINT spts[ALIGN_MAX_POLY_PTS];
    int n = (p->n_pts < ALIGN_MAX_POLY_PTS) ? p->n_pts : ALIGN_MAX_POLY_PTS;
    int anchor = 0;
    for (int i = 0; i < n; ++i) {
        spts[i].x = (int)llround(g_app.pan_x + p->pts[i].x * sx);
        spts[i].y = (int)llround(g_app.pan_y + p->pts[i].y * sy);
        if (spts[i].y < spts[anchor].y || (spts[i].y == spts[anchor].y && spts[i].x < spts[anchor].x)) {
            anchor = i;
        }
    }

    GdiFlush();
    alpha_fill_poly_bgra(bits, cw, ch, spts, n, col, 40);

    HPEN pen = CreatePen(PS_SOLID, 2, col);
    HPEN oldp = (HPEN)SelectObject(hdc, pen);
    HBRUSH oldb = (HBRUSH)SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Polygon(hdc, spts, n);
    SelectObject(hdc, oldb);
    SelectObject(hdc, oldp);
    DeleteObject(pen);

    if (!align_polygon_is_rect(p, NULL)) {
        for (int i = 0; i < n; ++i) {
            draw_vertex_dot(hdc, spts[i].x, spts[i].y, 3, col, RGB(255, 255, 255));
        }
    }

    draw_label_pill(hdc, spts[anchor].x, spts[anchor].y, col, label);
}

static void screen_to_img_pt(POINT pt, int lw, int lh, int pw, int ph, int *out_x, int *out_y) {
    double sx = (double)lw / pw;
    double sy = (double)lh / ph;
    int ix = (int)llround((pt.x - g_app.pan_x) / g_app.zoom * sx);
    int iy = (int)llround((pt.y - g_app.pan_y) / g_app.zoom * sy);
    if (ix < 0) ix = 0;
    if (iy < 0) iy = 0;
    if (ix > lw) ix = lw;
    if (iy > lh) iy = lh;
    if (out_x) *out_x = ix;
    if (out_y) *out_y = iy;
}

static void img_to_screen_pt(int ix, int iy, int lw, int lh, int pw, int ph, POINT *out) {
    double sx = (double)pw / lw * g_app.zoom;
    double sy = (double)ph / lh * g_app.zoom;
    out->x = (int)llround(g_app.pan_x + ix * sx);
    out->y = (int)llround(g_app.pan_y + iy * sy);
}

static void finish_active_polygon(void) {
    if (!g_app.poly_active) return;
    if (g_app.poly_draft.n_pts < 3) {
        SetWindowTextW(g_app.h_status, L"多边形至少需要 3 个顶点才能闭合");
        return;
    }
    AlignPolygon norm;
    int ok = align_normalize_polygon(&g_app.poly_draft, g_app.orig_w, g_app.orig_h, &norm);
    g_app.poly_active = 0;
    g_app.poly_draft.n_pts = 0;
    g_app.poly_snap_close = 0;
    if (!ok) {
        SetWindowTextW(g_app.h_status, L"多边形面积过小或顶点重合，已忽略");
        InvalidateRect(g_app.canvas, NULL, FALSE);
        return;
    }
    invalidate_quality();
    AlignBox bb;
    align_polygon_bbox(&norm, &bb);
    wchar_t msg[256];
    if (g_app.draw_mode == DRAW_SUBJECT) {
        g_app.subject_poly = norm;
        g_app.has_subject = 1;
        swprintf(msg, 256, L"更新滑坡主体区（%d 顶点，外接框 [%d,%d,%d,%d]）", norm.n_pts, bb.x1, bb.y1, bb.x2, bb.y2);
    } else if (g_app.draw_mode == DRAW_SENSOR && g_app.n_sensor < ALIGN_MAX_MASKS) {
        g_app.sensor_polys[g_app.n_sensor++] = norm;
        if (g_app.n_mask_hist < ALIGN_MAX_MASKS * 2) g_app.mask_hist[g_app.n_mask_hist++] = 0;
        swprintf(msg, 256, L"添加固定水印屏蔽区 #%d（%d 顶点）", g_app.n_sensor, norm.n_pts);
    } else if (g_app.draw_mode == DRAW_SCENE && g_app.n_scene < ALIGN_MAX_MASKS) {
        g_app.scene_polys[g_app.n_scene++] = norm;
        if (g_app.n_mask_hist < ALIGN_MAX_MASKS * 2) g_app.mask_hist[g_app.n_mask_hist++] = 1;
        swprintf(msg, 256, L"添加场景干扰屏蔽区 #%d（%d 顶点）", g_app.n_scene, norm.n_pts);
    } else {
        swprintf(msg, 256, L"屏蔽区数量已达上限 (%d)", ALIGN_MAX_MASKS);
    }
    append_log(msg);
    SetWindowTextW(g_app.h_status, msg);
    InvalidateRect(g_app.canvas, NULL, FALSE);
}

static void undo_active_polygon_vertex(void) {
    if (!g_app.poly_active) return;
    if (g_app.poly_draft.n_pts > 0) g_app.poly_draft.n_pts--;
    if (g_app.poly_draft.n_pts == 0) {
        cancel_active_polygon(0);
    } else {
        g_app.poly_snap_close = 0;
        wchar_t msg[128];
        swprintf(msg, 128, L"已撤销顶点，当前共 %d 个顶点", g_app.poly_draft.n_pts);
        SetWindowTextW(g_app.h_status, msg);
        InvalidateRect(g_app.canvas, NULL, FALSE);
    }
}

static LRESULT CALLBACK CanvasProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_SETCURSOR:
        if (LOWORD(lp) == HTCLIENT) {
            if (g_app.dragging_pan) {
                SetCursor(LoadCursorW(NULL, IDC_SIZEALL));
                return TRUE;
            }
            if (g_app.draw_mode == DRAW_CALIBRATION || (g_app.draw_mode != DRAW_PAN && g_app.view_mode == VIEW_RAW &&
                g_app.cur_index == g_app.ref_index && g_app.n_images > 0)) {
                SetCursor(LoadCursorW(NULL, IDC_CROSS));
                return TRUE;
            }
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc_scr = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        int cw = rc.right - rc.left, ch = rc.bottom - rc.top;
        if (cw <= 0 || ch <= 0) {
            EndPaint(hwnd, &ps);
            return 0;
        }
        HDC mem = CreateCompatibleDC(hdc_scr);
        BITMAPINFO bmi32;
        ZeroMemory(&bmi32, sizeof(bmi32));
        bmi32.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi32.bmiHeader.biWidth = cw;
        bmi32.bmiHeader.biHeight = -ch; /* top-down */
        bmi32.bmiHeader.biPlanes = 1;
        bmi32.bmiHeader.biBitCount = 32;
        bmi32.bmiHeader.biCompression = BI_RGB;
        void *back_bits = NULL;
        HBITMAP bmp = CreateDIBSection(hdc_scr, &bmi32, DIB_RGB_COLORS, &back_bits, NULL, 0);
        HBITMAP old_bmp = (HBITMAP)SelectObject(mem, bmp);

        HBRUSH bg = CreateSolidBrush(RGB(30, 34, 40));
        FillRect(mem, &rc, bg);
        DeleteObject(bg);

        int lw = 0, lh = 0;
        AlignPreviewImg *img = get_active_preview(&lw, &lh);
        if (img && img->rgb && back_bits) {
            int stride_in = img->width * 3;
            int stride_dib = (stride_in + 3) & ~3;
            if (!g_app.dib_cache || g_app.dib_w != img->width || g_app.dib_h != img->height || g_app.dib_src_ptr != img->rgb) {
                invalidate_dib_cache();
                g_app.dib_cache = (unsigned char *)malloc((size_t)stride_dib * img->height);
                if (g_app.dib_cache) {
                    for (int r = 0; r < img->height; ++r) {
                        const unsigned char *s = img->rgb + (size_t)r * stride_in;
                        unsigned char *d = g_app.dib_cache + (size_t)r * stride_dib;
                        for (int c = 0; c < img->width; ++c) {
                            d[3 * c + 0] = s[3 * c + 2];
                            d[3 * c + 1] = s[3 * c + 1];
                            d[3 * c + 2] = s[3 * c + 0];
                        }
                    }
                    g_app.dib_w = img->width;
                    g_app.dib_h = img->height;
                    g_app.dib_stride = stride_dib;
                    g_app.dib_src_ptr = img->rgb;
                }
            }
            if (g_app.dib_cache) {
                BITMAPINFO bmi;
                ZeroMemory(&bmi, sizeof(bmi));
                bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                bmi.bmiHeader.biWidth = img->width;
                bmi.bmiHeader.biHeight = -img->height;
                bmi.bmiHeader.biPlanes = 1;
                bmi.bmiHeader.biBitCount = 24;
                bmi.bmiHeader.biCompression = BI_RGB;
                SetStretchBltMode(mem, HALFTONE);
                SetBrushOrgEx(mem, 0, 0, NULL);
                StretchDIBits(
                    mem,
                    (int)llround(g_app.pan_x), (int)llround(g_app.pan_y),
                    (int)llround(img->width * g_app.zoom), (int)llround(img->height * g_app.zoom),
                    0, 0, img->width, img->height,
                    g_app.dib_cache, &bmi, DIB_RGB_COLORS, SRCCOPY
                );
            }

            if (g_app.view_mode == VIEW_RAW && g_app.cur_index == g_app.ref_index) {
                if (g_app.has_subject)
                    draw_poly_overlay(mem, (unsigned char *)back_bits, cw, ch, &g_app.subject_poly, lw, lh, img->width, img->height, RGB(229, 57, 53), L"滑坡主体区");
                for (int i = 0; i < g_app.n_sensor; ++i) {
                    wchar_t lb[64];
                    swprintf(lb, 64, g_app.n_sensor > 1 ? L"固定水印 #%d" : L"固定水印", i + 1);
                    draw_poly_overlay(mem, (unsigned char *)back_bits, cw, ch, &g_app.sensor_polys[i], lw, lh, img->width, img->height, RGB(251, 140, 0), lb);
                }
                for (int i = 0; i < g_app.n_scene; ++i) {
                    wchar_t lb[64];
                    swprintf(lb, 64, g_app.n_scene > 1 ? L"场景干扰 #%d" : L"场景干扰", i + 1);
                    draw_poly_overlay(mem, (unsigned char *)back_bits, cw, ch, &g_app.scene_polys[i], lw, lh, img->width, img->height, RGB(142, 36, 170), lb);
                }
                if (g_app.has_roi)
                    draw_box_overlay(mem, (unsigned char *)back_bits, cw, ch, &g_app.roi_box, lw, lh, img->width, img->height, RGB(46, 125, 50), 1, L"导出 ROI");
            }

            if (g_app.dragging_box) {
                COLORREF col = draw_mode_color(g_app.draw_mode);
                HPEN pen = CreatePen(PS_DASH, 2, col);
                HPEN oldp = (HPEN)SelectObject(mem, pen);
                HBRUSH oldb = (HBRUSH)SelectObject(mem, GetStockObject(NULL_BRUSH));
                if (g_app.draw_mode == DRAW_CALIBRATION) {
                    MoveToEx(mem, g_app.drag_start.x, g_app.drag_start.y, NULL);
                    LineTo(mem, g_app.drag_cur.x, g_app.drag_cur.y);
                } else {
                    Rectangle(mem, g_app.drag_start.x, g_app.drag_start.y, g_app.drag_cur.x, g_app.drag_cur.y);
                }
                SelectObject(mem, oldb);
                SelectObject(mem, oldp);
                DeleteObject(pen);
            }

            if (g_app.poly_active && g_app.poly_draft.n_pts > 0 && lw > 0 && lh > 0) {
                COLORREF col = draw_mode_color(g_app.draw_mode);
                POINT spts[ALIGN_MAX_POLY_PTS + 2];
                int n = g_app.poly_draft.n_pts;
                for (int i = 0; i < n; ++i) {
                    img_to_screen_pt(g_app.poly_draft.pts[i].x, g_app.poly_draft.pts[i].y, lw, lh, img->width, img->height, &spts[i]);
                }
                int nf = n;
                if (!g_app.poly_snap_close) spts[nf++] = g_app.poly_hover;
                if (nf >= 3) {
                    GdiFlush();
                    alpha_fill_poly_bgra((unsigned char *)back_bits, cw, ch, spts, nf, col, 36);
                }
                if (n >= 2) {
                    HPEN ps_pen = CreatePen(PS_SOLID, 2, col);
                    HPEN oldp = (HPEN)SelectObject(mem, ps_pen);
                    Polyline(mem, spts, n);
                    SelectObject(mem, oldp);
                    DeleteObject(ps_pen);
                }
                HPEN pd_pen = CreatePen(PS_DASH, 2, col);
                HPEN oldp2 = (HPEN)SelectObject(mem, pd_pen);
                POINT target = g_app.poly_snap_close ? spts[0] : g_app.poly_hover;
                MoveToEx(mem, spts[n - 1].x, spts[n - 1].y, NULL);
                LineTo(mem, target.x, target.y);
                if (n >= 2 && !g_app.poly_snap_close) {
                    SelectObject(mem, oldp2);
                    DeleteObject(pd_pen);
                    HPEN pd2 = CreatePen(PS_DOT, 1, col);
                    oldp2 = (HPEN)SelectObject(mem, pd2);
                    MoveToEx(mem, g_app.poly_hover.x, g_app.poly_hover.y, NULL);
                    LineTo(mem, spts[0].x, spts[0].y);
                    SelectObject(mem, oldp2);
                    DeleteObject(pd2);
                } else {
                    SelectObject(mem, oldp2);
                    DeleteObject(pd_pen);
                }
                for (int i = 0; i < n; ++i) {
                    if (i == 0 && g_app.poly_snap_close) {
                        draw_vertex_dot(mem, spts[i].x, spts[i].y, 6, RGB(250, 204, 21), RGB(255, 255, 255));
                    } else if (i == 0) {
                        draw_vertex_dot(mem, spts[i].x, spts[i].y, 5, col, RGB(255, 255, 255));
                    } else {
                        draw_vertex_dot(mem, spts[i].x, spts[i].y, 3, col, RGB(255, 255, 255));
                    }
                }
            }
        } else {
            HFONT oldf = (HFONT)SelectObject(mem, g_app.font_ui);
            SetBkMode(mem, TRANSPARENT);
            SetTextColor(mem, RGB(170, 180, 196));
            const wchar_t *hint = L"请点击左侧「导入图像...」或直接拖拽图像 / 文件夹到此处";
            DrawTextW(mem, hint, -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            SelectObject(mem, oldf);
        }

        BitBlt(hdc_scr, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
        SelectObject(mem, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem);
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_MOUSEWHEEL: {
        short delta = GET_WHEEL_DELTA_WPARAM(wp);
        POINT pt = { (short)LOWORD(lp), (short)HIWORD(lp) };
        ScreenToClient(hwnd, &pt);
        double old_z = g_app.zoom;
        double fac = (delta > 0) ? 1.18 : (1.0 / 1.18);
        g_app.zoom = fmax(0.05, fmin(8.0, g_app.zoom * fac));
        double ix = (pt.x - g_app.pan_x) / old_z;
        double iy = (pt.y - g_app.pan_y) / old_z;
        g_app.pan_x = pt.x - ix * g_app.zoom;
        g_app.pan_y = pt.y - iy * g_app.zoom;
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    case WM_MBUTTONDOWN: {
        POINT pt = { (short)LOWORD(lp), (short)HIWORD(lp) };
        SetCapture(hwnd);
        g_app.drag_cur = pt;
        g_app.dragging_pan = 1;
        SetCursor(LoadCursorW(NULL, IDC_SIZEALL));
        return 0;
    }
    case WM_MBUTTONUP: {
        if (g_app.dragging_pan) {
            ReleaseCapture();
            g_app.dragging_pan = 0;
        }
        return 0;
    }
    case WM_RBUTTONDOWN: {
        if (g_app.poly_active) {
            if (g_app.poly_draft.n_pts >= 3) finish_active_polygon();
            else cancel_active_polygon(0);
            return 0;
        }
        return 0;
    }
    case WM_LBUTTONDOWN: {
        POINT pt = { (short)LOWORD(lp), (short)HIWORD(lp) };
        SetFocus(hwnd);
        if (g_app.draw_mode == DRAW_CALIBRATION &&
            (!g_app.has_result || g_app.view_mode != VIEW_ALIGNED || g_app.cur_index != g_app.result.ref_index))
            g_app.draw_mode = DRAW_PAN;
        if (g_app.draw_mode != DRAW_CALIBRATION &&
            (g_app.draw_mode == DRAW_PAN || g_app.view_mode != VIEW_RAW || g_app.cur_index != g_app.ref_index)) {
            SetCapture(hwnd);
            g_app.drag_start = pt;
            g_app.drag_cur = pt;
            g_app.dragging_pan = 1;
            return 0;
        }
        if (is_poly_draw_active_mode()) {
            int lw = 0, lh = 0;
            AlignPreviewImg *img = get_active_preview(&lw, &lh);
            if (!img || lw <= 0 || lh <= 0) return 0;
            if (g_app.poly_active && g_app.poly_draft.n_pts >= 3) {
                POINT p0;
                img_to_screen_pt(g_app.poly_draft.pts[0].x, g_app.poly_draft.pts[0].y, lw, lh, img->width, img->height, &p0);
                if (hypot((double)(pt.x - p0.x), (double)(pt.y - p0.y)) <= 12.0) {
                    finish_active_polygon();
                    return 0;
                }
            }
            if (!g_app.poly_active) {
                g_app.poly_active = 1;
                g_app.poly_draft.n_pts = 0;
                g_app.poly_snap_close = 0;
            }
            if (g_app.poly_draft.n_pts > 0) {
                POINT pl;
                int li = g_app.poly_draft.n_pts - 1;
                img_to_screen_pt(g_app.poly_draft.pts[li].x, g_app.poly_draft.pts[li].y, lw, lh, img->width, img->height, &pl);
                if (hypot((double)(pt.x - pl.x), (double)(pt.y - pl.y)) < 3.0) return 0;
            }
            if (g_app.poly_draft.n_pts < ALIGN_MAX_POLY_PTS) {
                int ix = 0, iy = 0;
                screen_to_img_pt(pt, lw, lh, img->width, img->height, &ix, &iy);
                g_app.poly_draft.pts[g_app.poly_draft.n_pts].x = ix;
                g_app.poly_draft.pts[g_app.poly_draft.n_pts].y = iy;
                g_app.poly_draft.n_pts++;
                g_app.poly_hover = pt;
                g_app.poly_snap_close = 0;
                wchar_t msg[160];
                swprintf(msg, 160, L"多边形绘制中：已放置 %d 点（首点/双击/右键/Enter 闭合，Backspace 撤点，Esc 取消）", g_app.poly_draft.n_pts);
                SetWindowTextW(g_app.h_status, msg);
                InvalidateRect(hwnd, NULL, FALSE);
            }
            return 0;
        }
        SetCapture(hwnd);
        g_app.drag_start = pt;
        g_app.drag_cur = pt;
        g_app.dragging_box = 1;
        return 0;
    }
    case WM_MOUSEMOVE: {
        POINT pt = { (short)LOWORD(lp), (short)HIWORD(lp) };
        if (g_app.dragging_pan) {
            g_app.pan_x += pt.x - g_app.drag_cur.x;
            g_app.pan_y += pt.y - g_app.drag_cur.y;
            g_app.drag_cur = pt;
            InvalidateRect(hwnd, NULL, FALSE);
        } else if (g_app.dragging_box) {
            g_app.drag_cur = pt;
            InvalidateRect(hwnd, NULL, FALSE);
        } else if (g_app.poly_active && g_app.poly_draft.n_pts > 0) {
            int lw = 0, lh = 0;
            AlignPreviewImg *img = get_active_preview(&lw, &lh);
            g_app.poly_hover = pt;
            g_app.poly_snap_close = 0;
            if (img && lw > 0 && lh > 0 && g_app.poly_draft.n_pts >= 3) {
                POINT p0;
                img_to_screen_pt(g_app.poly_draft.pts[0].x, g_app.poly_draft.pts[0].y, lw, lh, img->width, img->height, &p0);
                if (hypot((double)(pt.x - p0.x), (double)(pt.y - p0.y)) <= 12.0) {
                    g_app.poly_snap_close = 1;
                }
            }
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    }
    case WM_LBUTTONUP: {
        if (g_app.dragging_box || g_app.dragging_pan) ReleaseCapture();
        if (g_app.dragging_box) {
            g_app.dragging_box = 0;
            int lw = 0, lh = 0;
            AlignPreviewImg *img = get_active_preview(&lw, &lh);
            if (img && lw > 0 && lh > 0) {
                int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
                screen_to_img_pt(g_app.drag_start, lw, lh, img->width, img->height, &x1, &y1);
                screen_to_img_pt(g_app.drag_cur, lw, lh, img->width, img->height, &x2, &y2);
                if (g_app.draw_mode == DRAW_CALIBRATION) {
                    g_app.calibration_pixel_length = hypot((double)(x2 - x1), (double)(y2 - y1));
                    g_app.draw_mode = DRAW_PAN;
                    CheckRadioButton(g_app.hwnd, ID_DRAW_PAN, ID_DRAW_ROI, ID_DRAW_PAN);
                    invalidate_quality();
                    InvalidateRect(hwnd, NULL, FALSE);
                    show_report_settings(g_app.hwnd);
                    return 0;
                }
                if (x1 > x2) { int t = x1; x1 = x2; x2 = t; }
                if (y1 > y2) { int t = y1; y1 = y2; y2 = t; }
                if (x2 - x1 >= 8 && y2 - y1 >= 8) {
                    AlignBox bx = {x1, y1, x2, y2};
                    AlignPolygon bp;
                    align_box_to_polygon(bx, &bp);
                    if (g_app.draw_mode == DRAW_SUBJECT) {
                        g_app.subject_poly = bp;
                        g_app.has_subject = 1;
                    } else if (g_app.draw_mode == DRAW_SENSOR && g_app.n_sensor < ALIGN_MAX_MASKS) {
                        g_app.sensor_polys[g_app.n_sensor++] = bp;
                        if (g_app.n_mask_hist < ALIGN_MAX_MASKS * 2) g_app.mask_hist[g_app.n_mask_hist++] = 0;
                    } else if (g_app.draw_mode == DRAW_SCENE && g_app.n_scene < ALIGN_MAX_MASKS) {
                        g_app.scene_polys[g_app.n_scene++] = bp;
                        if (g_app.n_mask_hist < ALIGN_MAX_MASKS * 2) g_app.mask_hist[g_app.n_mask_hist++] = 1;
                    } else if (g_app.draw_mode == DRAW_ROI) {
                        g_app.roi_box = bx;
                        g_app.has_roi = 1;
                    }
                }
            }
            InvalidateRect(hwnd, NULL, FALSE);
        }
        g_app.dragging_pan = 0;
        return 0;
    }
    case WM_LBUTTONDBLCLK:
        if (g_app.poly_active && g_app.poly_draft.n_pts >= 3) {
            finish_active_polygon();
        } else if (g_app.draw_mode == DRAW_PAN) {
            canvas_fit_to_window();
        }
        return 0;
    case WM_SIZE:
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

/* ---------------- Worker Thread ---------------- */

typedef struct {
    AlignConfigC cfg;
    wchar_t *paths[MAX_IMAGES];
    wchar_t out_dir[1024];
    int ret;
    AlignResultC res;
    wchar_t err[512];
} WorkerJob;

static void cb_progress(int pct, const wchar_t *msg, void *ud) {
    (void)ud;
    wchar_t *copy = _wcsdup(msg ? msg : L"");
    PostMessageW(g_app.hwnd, WM_APP_PROGRESS, (WPARAM)pct, (LPARAM)copy);
}

static void cb_log(const wchar_t *msg, void *ud) {
    (void)ud;
    wchar_t *copy = _wcsdup(msg ? msg : L"");
    PostMessageW(g_app.hwnd, WM_APP_LOG, 0, (LPARAM)copy);
}

static int cb_cancel(void *ud) {
    (void)ud;
    return InterlockedCompareExchange(&g_app.cancel_flag, 0, 0) != 0;
}

static DWORD WINAPI worker_proc(LPVOID param) {
    WorkerJob *job = (WorkerJob *)param;
    job->ret = align_run_c(&job->cfg, cb_progress, cb_log, cb_cancel, job, &job->res, job->err, 512);
    PostMessageW(g_app.hwnd, WM_APP_DONE, 0, (LPARAM)job);
    return 0;
}

static void start_or_cancel(void) {
    if (g_app.running) {
        InterlockedExchange(&g_app.cancel_flag, 1);
        SetWindowTextW(g_app.h_status, L"正在取消...");
        EnableWindow(g_app.h_btn_run, FALSE);
        return;
    }
    if (g_app.n_images < 2) {
        MessageBoxW(g_app.hwnd, L"请至少导入 2 张需要对齐的图像。", L"提示", MB_ICONWARNING);
        return;
    }
    int exp_roi = (SendMessageW(g_app.h_chk_roi, BM_GETCHECK, 0, 0) == BST_CHECKED);
    int exp_full = (SendMessageW(g_app.h_chk_full, BM_GETCHECK, 0, 0) == BST_CHECKED);
    int exp_ana = SendMessageW(g_app.h_chk_ana, BM_GETCHECK, 0, 0) == BST_CHECKED;
    if (!exp_roi && !exp_full && !exp_ana && !g_app.export_displacement) {
        MessageBoxW(g_app.hwnd, L"请至少选择一项图像或位移报告导出。", L"提示", MB_ICONWARNING);
        return;
    }
    if (g_app.export_displacement && g_app.displacement_unit != 0 &&
        (!isfinite(g_app.calibration_pixel_length) || g_app.calibration_pixel_length <= 0 ||
         !isfinite(g_app.calibration_physical_length) || g_app.calibration_physical_length <= 0)) {
        MessageBoxW(g_app.hwnd, L"请先在「位移报告与标定」中完成物体长度标定。", L"标定无效", MB_ICONWARNING);
        return;
    }

    invalidate_quality();
    WorkerJob *job = (WorkerJob *)calloc(1, sizeof(WorkerJob));
    for (int i = 0; i < g_app.n_images; ++i) job->paths[i] = _wcsdup(g_app.img_paths[i]);
    GetWindowTextW(g_app.h_edit_out, job->out_dir, 1024);

    wchar_t tb[64];
    GetWindowTextW(g_app.h_edit_f, tb, 64); double f_v = _wtof(tb);
    GetWindowTextW(g_app.h_edit_k1, tb, 64); double k1_v = _wtof(tb);
    GetWindowTextW(g_app.h_edit_k2, tb, 64); double k2_v = _wtof(tb);

    cancel_active_polygon(1);
    job->cfg.n_images = g_app.n_images;
    job->cfg.image_paths = (const wchar_t **)job->paths;
    job->cfg.ref_index = g_app.ref_index;
    job->cfg.mode = (int)SendMessageW(g_app.h_combo_mode, CB_GETCURSEL, 0, 0);
    job->cfg.has_subject = g_app.has_subject;
    job->cfg.subject_poly = g_app.subject_poly;
    job->cfg.n_sensor_masks = g_app.n_sensor;
    memcpy(job->cfg.sensor_masks, g_app.sensor_polys, sizeof(g_app.sensor_polys));
    job->cfg.n_scene_masks = g_app.n_scene;
    memcpy(job->cfg.scene_masks, g_app.scene_polys, sizeof(g_app.scene_polys));
    job->cfg.has_roi_box = g_app.has_roi;
    job->cfg.roi_box = g_app.roi_box;
    job->cfg.f_init = f_v;
    job->cfg.k1_init = k1_v;
    job->cfg.k2_init = k2_v;
    job->cfg.output_dir = job->out_dir;
    job->cfg.export_format = (int)SendMessageW(g_app.h_combo_fmt, CB_GETCURSEL, 0, 0);
    job->cfg.export_full = exp_full;
    job->cfg.export_roi = exp_roi;
    job->cfg.export_anaglyph = (SendMessageW(g_app.h_chk_ana, BM_GETCHECK, 0, 0) == BST_CHECKED);
    job->cfg.export_metadata = 1;
    job->cfg.export_displacement = g_app.export_displacement;
    job->cfg.displacement_unit = g_app.displacement_unit;
    job->cfg.calibration_pixel_length = g_app.calibration_pixel_length;
    job->cfg.calibration_physical_length = g_app.calibration_physical_length;

    InterlockedExchange(&g_app.cancel_flag, 0);
    g_app.running = 1;
    SetWindowTextW(g_app.h_btn_run, L"取消任务");
    SendMessageW(g_app.h_prog, PBM_SETPOS, 0, 0);
    g_app.worker = CreateThread(NULL, 0, worker_proc, job, 0, NULL);
}

static void layout_controls(int W, int H) {
    int left_w = 340;
    int pad = 10;
    int right_x = left_w + pad * 2;
    int right_w = W - right_x - pad;
    if (right_w < 300) right_w = 300;

    /* Right top toolbar */
    int ty = 10;
    MoveWindow(g_app.h_btn_view_raw,     right_x,       ty, 86, 28, TRUE);
    MoveWindow(g_app.h_btn_view_aligned, right_x + 90,  ty, 86, 28, TRUE);
    MoveWindow(g_app.h_btn_view_ana,     right_x + 180, ty, 94, 28, TRUE);
    MoveWindow(g_app.h_btn_blink,        right_x + 282, ty, 64, 28, TRUE);
    int fit_x = right_x + right_w - 110;
    MoveWindow(GetDlgItem(g_app.hwnd, ID_BTN_FIT), fit_x, ty, 52, 28, TRUE);
    MoveWindow(GetDlgItem(g_app.hwnd, ID_BTN_100), fit_x + 56, ty, 54, 28, TRUE);
    int sl_x = right_x + 356;
    int lbl_w = 148;
    int sl_w = fit_x - sl_x - lbl_w - 12;
    if (sl_w < 60) sl_w = 60;
    MoveWindow(g_app.h_slider, sl_x, ty + 2, sl_w, 26, TRUE);
    MoveWindow(g_app.h_lbl_frame, sl_x + sl_w + 6, ty + 5, lbl_w, 22, TRUE);

    /* Right bottom status + progress + log */
    int log_h = 135;
    int prog_y = H - log_h - 36;
    MoveWindow(g_app.h_status, right_x, prog_y + 2, right_w - 250, 22, TRUE);
    MoveWindow(g_app.h_prog, right_x + right_w - 242, prog_y, 242, 22, TRUE);
    MoveWindow(g_app.h_log, right_x, H - log_h - 10, right_w, log_h, TRUE);

    /* Canvas */
    int canvas_y = ty + 36;
    int canvas_h = prog_y - canvas_y - 8;
    if (canvas_h < 200) canvas_h = 200;
    MoveWindow(g_app.canvas, right_x, canvas_y, right_w, canvas_h, TRUE);
}

static HWND make_ctrl(const wchar_t *cls, const wchar_t *txt, DWORD style, int x, int y, int w, int h, HWND parent, int id, HFONT font) {
    HWND hw = CreateWindowExW(0, cls, txt, WS_CHILD | WS_VISIBLE | style, x, y, w, h, parent, (HMENU)(INT_PTR)id, GetModuleHandleW(NULL), NULL);
    if (font) SendMessageW(hw, WM_SETFONT, (WPARAM)font, TRUE);
    return hw;
}

static void build_controls(HWND hwnd) {
    g_app.font_ui = CreateFontW(-13, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Microsoft YaHei UI");
    g_app.font_bold = CreateFontW(-13, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Microsoft YaHei UI");
    g_app.font_log = CreateFontW(-12, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Consolas");

    int x = 10, y = 8, lw = 340;
    /* Group 1: Import */
    make_ctrl(L"BUTTON", L"1. 图像序列导入", BS_GROUPBOX, x, y, lw, 216, hwnd, 0, g_app.font_bold);
    make_ctrl(L"BUTTON", L"导入图像...", 0, x + 10, y + 23, 102, 26, hwnd, ID_BTN_IMPORT_FILES, g_app.font_ui);
    make_ctrl(L"BUTTON", L"导入文件夹...", 0, x + 118, y + 23, 114, 26, hwnd, ID_BTN_IMPORT_DIR, g_app.font_ui);
    make_ctrl(L"BUTTON", L"清空", 0, x + 238, y + 23, 92, 26, hwnd, ID_BTN_CLEAR_LIST, g_app.font_ui);
    g_app.h_list = CreateWindowExW(WS_EX_CLIENTEDGE, L"LISTBOX", NULL,
        WS_CHILD | WS_VISIBLE | WS_VSCROLL | LBS_NOTIFY | LBS_NOINTEGRALHEIGHT,
        x + 10, y + 55, 320, 118, hwnd, (HMENU)ID_LIST_FILES, GetModuleHandleW(NULL), NULL);
    SendMessageW(g_app.h_list, WM_SETFONT, (WPARAM)g_app.font_ui, TRUE);
    g_app.h_btn_open_project = make_ctrl(L"BUTTON", L"打开项目...", 0, x + 10, y + 51, 155, 26, hwnd, ID_BTN_OPEN_PROJECT, g_app.font_ui);
    g_app.h_btn_save_project = make_ctrl(L"BUTTON", L"保存项目...", 0, x + 175, y + 51, 155, 26, hwnd, ID_BTN_SAVE_PROJECT, g_app.font_ui);
    SetWindowPos(g_app.h_list, NULL, x + 10, y + 80, 320, 93, SWP_NOZORDER);
    make_ctrl(L"BUTTON", L"设为参考帧", 0, x + 10, y + 180, 100, 26, hwnd, ID_BTN_SET_REF, g_app.font_ui);
    make_ctrl(L"BUTTON", L"上移", 0, x + 115, y + 180, 66, 26, hwnd, ID_BTN_MOVE_UP, g_app.font_ui);
    make_ctrl(L"BUTTON", L"下移", 0, x + 186, y + 180, 66, 26, hwnd, ID_BTN_MOVE_DN, g_app.font_ui);
    make_ctrl(L"BUTTON", L"移除", 0, x + 257, y + 180, 73, 26, hwnd, ID_BTN_REMOVE, g_app.font_ui);

    /* Group 2: Draw Regions (Rect / Manual Polygon) */
    y = 232;
    make_ctrl(L"BUTTON", L"2. 区域框选（参考帧：矩形 / 多边形）", BS_GROUPBOX, x, y, lw, 222, hwnd, 0, g_app.font_bold);
    make_ctrl(L"STATIC", L"绘制形状：", 0, x + 10, y + 26, 68, 20, hwnd, 0, g_app.font_ui);
    g_app.h_shape_btns[0] = make_ctrl(L"BUTTON", L"矩形拖拽", BS_AUTORADIOBUTTON | BS_PUSHLIKE | WS_GROUP, x + 80, y + 22, 122, 25, hwnd, ID_SHAPE_RECT, g_app.font_ui);
    g_app.h_shape_btns[1] = make_ctrl(L"BUTTON", L"多边形绘制", BS_AUTORADIOBUTTON | BS_PUSHLIKE, x + 208, y + 22, 122, 25, hwnd, ID_SHAPE_POLY, g_app.font_ui);
    SendMessageW(g_app.h_shape_btns[0], BM_SETCHECK, BST_CHECKED, 0);

    g_app.h_draw_btns[0] = make_ctrl(L"BUTTON", L"浏览/平移", BS_AUTORADIOBUTTON | BS_PUSHLIKE | WS_GROUP, x + 10, y + 53, 155, 26, hwnd, ID_DRAW_PAN, g_app.font_ui);
    g_app.h_draw_btns[1] = make_ctrl(L"BUTTON", L"主体区 (红·单区)", BS_AUTORADIOBUTTON | BS_PUSHLIKE, x + 172, y + 53, 158, 26, hwnd, ID_DRAW_SUBJECT, g_app.font_ui);
    g_app.h_draw_btns[2] = make_ctrl(L"BUTTON", L"水印屏蔽 (橙·多区)", BS_AUTORADIOBUTTON | BS_PUSHLIKE, x + 10, y + 84, 155, 26, hwnd, ID_DRAW_SENSOR, g_app.font_ui);
    g_app.h_draw_btns[3] = make_ctrl(L"BUTTON", L"干扰屏蔽 (紫·多区)", BS_AUTORADIOBUTTON | BS_PUSHLIKE, x + 172, y + 84, 158, 26, hwnd, ID_DRAW_SCENE, g_app.font_ui);
    g_app.h_draw_btns[4] = make_ctrl(L"BUTTON", L"导出裁剪 ROI (绿·矩形·可选)", BS_AUTORADIOBUTTON | BS_PUSHLIKE, x + 10, y + 115, 320, 26, hwnd, ID_DRAW_ROI, g_app.font_ui);
    SendMessageW(g_app.h_draw_btns[0], BM_SETCHECK, BST_CHECKED, 0);
    make_ctrl(L"STATIC", L"左键加点，首点/双击/右键/Enter闭合，退格撤点\n橙固定(水印) · 紫随场景移 · Esc取消 · 中键平移", WS_GROUP, x + 10, y + 146, 320, 36, hwnd, 0, g_app.font_ui);
    make_ctrl(L"BUTTON", L"恢复默认", 0, x + 10, y + 188, 76, 26, hwnd, ID_BTN_DEF_BOXES, g_app.font_ui);
    make_ctrl(L"BUTTON", L"撤销屏蔽", 0, x + 91, y + 188, 76, 26, hwnd, ID_BTN_UNDO_MASK, g_app.font_ui);
    make_ctrl(L"BUTTON", L"清空屏蔽", 0, x + 172, y + 188, 76, 26, hwnd, ID_BTN_CLR_MASKS, g_app.font_ui);
    make_ctrl(L"BUTTON", L"自动 ROI", 0, x + 253, y + 188, 77, 26, hwnd, ID_BTN_AUTO_ROI, g_app.font_ui);

    /* Group 3: Settings */
    y = 462;
    make_ctrl(L"BUTTON", L"3. 配准算法与导出设置", BS_GROUPBOX, x, y, lw, 234, hwnd, 0, g_app.font_bold);
    make_ctrl(L"STATIC", L"算法模式：", 0, x + 12, y + 26, 72, 20, hwnd, 0, g_app.font_ui);
    g_app.h_combo_mode = make_ctrl(L"COMBOBOX", NULL, CBS_DROPDOWNLIST, x + 84, y + 22, 244, 100, hwnd, ID_COMBO_MODE, g_app.font_ui);
    SendMessageW(g_app.h_combo_mode, CB_ADDSTRING, 0, (LPARAM)L"三维曲面补偿配准（推荐）");
    SendMessageW(g_app.h_combo_mode, CB_ADDSTRING, 0, (LPARAM)L"二维静态背景单应性（快速）");
    SendMessageW(g_app.h_combo_mode, CB_SETCURSEL, 0, 0);

    make_ctrl(L"STATIC", L"畸变初值：", 0, x + 12, y + 59, 72, 20, hwnd, 0, g_app.font_ui);
    make_ctrl(L"STATIC", L"f:", 0, x + 84, y + 59, 14, 20, hwnd, 0, g_app.font_ui);
    g_app.h_edit_f = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"0", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL, x + 99, y + 55, 52, 24, hwnd, (HMENU)ID_EDIT_F, GetModuleHandleW(NULL), NULL);
    SendMessageW(g_app.h_edit_f, WM_SETFONT, (WPARAM)g_app.font_ui, TRUE);
    make_ctrl(L"STATIC", L"k1:", 0, x + 157, y + 59, 22, 20, hwnd, 0, g_app.font_ui);
    g_app.h_edit_k1 = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"-0.09", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL, x + 180, y + 55, 58, 24, hwnd, (HMENU)ID_EDIT_K1, GetModuleHandleW(NULL), NULL);
    SendMessageW(g_app.h_edit_k1, WM_SETFONT, (WPARAM)g_app.font_ui, TRUE);
    make_ctrl(L"STATIC", L"k2:", 0, x + 244, y + 59, 22, 20, hwnd, 0, g_app.font_ui);
    g_app.h_edit_k2 = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"0.005", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL, x + 267, y + 55, 61, 24, hwnd, (HMENU)ID_EDIT_K2, GetModuleHandleW(NULL), NULL);
    SendMessageW(g_app.h_edit_k2, WM_SETFONT, (WPARAM)g_app.font_ui, TRUE);

    make_ctrl(L"STATIC", L"输出目录：", 0, x + 12, y + 92, 72, 20, hwnd, 0, g_app.font_ui);
    g_app.h_edit_out = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL, x + 84, y + 88, 184, 24, hwnd, (HMENU)ID_EDIT_OUT, GetModuleHandleW(NULL), NULL);
    SendMessageW(g_app.h_edit_out, WM_SETFONT, (WPARAM)g_app.font_ui, TRUE);
    make_ctrl(L"BUTTON", L"浏览...", 0, x + 272, y + 87, 56, 26, hwnd, ID_BTN_BROWSE_OUT, g_app.font_ui);

    make_ctrl(L"STATIC", L"导出格式：", 0, x + 12, y + 124, 72, 20, hwnd, 0, g_app.font_ui);
    g_app.h_combo_fmt = make_ctrl(L"COMBOBOX", NULL, CBS_DROPDOWNLIST, x + 84, y + 120, 244, 100, hwnd, ID_COMBO_FMT, g_app.font_ui);
    SendMessageW(g_app.h_combo_fmt, CB_ADDSTRING, 0, (LPARAM)L"PNG（无损，DIC 推荐）");
    SendMessageW(g_app.h_combo_fmt, CB_ADDSTRING, 0, (LPARAM)L"TIFF（无损）");
    SendMessageW(g_app.h_combo_fmt, CB_ADDSTRING, 0, (LPARAM)L"JPG（95% 质量）");
    SendMessageW(g_app.h_combo_fmt, CB_SETCURSEL, 0, 0);

    g_app.h_chk_roi = make_ctrl(L"BUTTON", L"导出零黑边滑坡 ROI 裁剪图（DIC 推荐）", BS_AUTOCHECKBOX, x + 12, y + 153, 316, 22, hwnd, ID_CHK_ROI, g_app.font_ui);
    g_app.h_chk_full = make_ctrl(L"BUTTON", L"导出全幅面对齐图", BS_AUTOCHECKBOX, x + 12, y + 178, 316, 22, hwnd, ID_CHK_FULL, g_app.font_ui);
    SetWindowPos(g_app.h_chk_full, NULL, x + 12, y + 178, 155, 22, SWP_NOZORDER);
    make_ctrl(L"BUTTON", L"位移报告与标定...", 0, x + 172, y + 176, 156, 25, hwnd, ID_BTN_REPORT_SETTINGS, g_app.font_ui);
    g_app.h_chk_ana = make_ctrl(L"BUTTON", L"导出红青叠影验证图 (PNG + PDF)", BS_AUTOCHECKBOX, x + 12, y + 203, 316, 22, hwnd, ID_CHK_ANA, g_app.font_ui);
    SendMessageW(g_app.h_chk_roi, BM_SETCHECK, BST_CHECKED, 0);
    SendMessageW(g_app.h_chk_full, BM_SETCHECK, BST_CHECKED, 0);
    SendMessageW(g_app.h_chk_ana, BM_SETCHECK, BST_CHECKED, 0);

    /* Group 4: Run */
    y = 704;
    make_ctrl(L"BUTTON", L"4. 执行与结果", BS_GROUPBOX, x, y, lw, 98, hwnd, 0, g_app.font_bold);
    g_app.h_btn_run = make_ctrl(L"BUTTON", L"开始对齐并导出", 0, x + 12, y + 23, 316, 33, hwnd, ID_BTN_RUN, g_app.font_bold);
    g_app.h_btn_open = make_ctrl(L"BUTTON", L"打开导出目录", 0, x + 12, y + 62, 316, 27, hwnd, ID_BTN_OPEN_OUT, g_app.font_ui);
    EnableWindow(g_app.h_btn_open, FALSE);
    SetWindowPos(g_app.h_btn_open, NULL, x + 12, y + 62, 104, 27, SWP_NOZORDER);
    g_app.h_btn_quality = make_ctrl(L"BUTTON", L"配准质量诊断", 0, x + 122, y + 62, 104, 27, hwnd, ID_BTN_QUALITY, g_app.font_ui);
    EnableWindow(g_app.h_btn_quality, FALSE);
    g_app.h_btn_report = make_ctrl(L"BUTTON", L"位移测量报告", 0, x + 232, y + 62, 96, 27, hwnd, ID_BTN_REPORT, g_app.font_ui);
    EnableWindow(g_app.h_btn_report, FALSE);

    /* Right preview toolbar */
    g_app.h_btn_view_raw = make_ctrl(L"BUTTON", L"原图与框选", BS_AUTORADIOBUTTON | BS_PUSHLIKE | WS_GROUP, 0, 0, 80, 28, hwnd, ID_VIEW_RAW, g_app.font_ui);
    g_app.h_btn_view_aligned = make_ctrl(L"BUTTON", L"对齐后预览", BS_AUTORADIOBUTTON | BS_PUSHLIKE, 0, 0, 80, 28, hwnd, ID_VIEW_ALIGNED, g_app.font_ui);
    g_app.h_btn_view_ana = make_ctrl(L"BUTTON", L"红青叠影", BS_AUTORADIOBUTTON | BS_PUSHLIKE, 0, 0, 80, 28, hwnd, ID_VIEW_ANA, g_app.font_ui);
    SendMessageW(g_app.h_btn_view_raw, BM_SETCHECK, BST_CHECKED, 0);
    EnableWindow(g_app.h_btn_view_aligned, FALSE);
    EnableWindow(g_app.h_btn_view_ana, FALSE);
    g_app.h_btn_blink = make_ctrl(L"BUTTON", L"轮播", WS_GROUP, 0, 0, 60, 28, hwnd, ID_BTN_BLINK, g_app.font_ui);
    g_app.h_slider = make_ctrl(TRACKBAR_CLASSW, NULL, TBS_HORZ | TBS_NOTICKS, 0, 0, 120, 24, hwnd, ID_SLIDER_FRAME, NULL);
    g_app.h_lbl_frame = make_ctrl(L"STATIC", L"0 / 0", SS_LEFT, 0, 0, 140, 20, hwnd, 0, g_app.font_ui);
    make_ctrl(L"BUTTON", L"适应", 0, 0, 0, 50, 28, hwnd, ID_BTN_FIT, g_app.font_ui);
    make_ctrl(L"BUTTON", L"100%", 0, 0, 0, 50, 28, hwnd, ID_BTN_100, g_app.font_ui);

    g_app.canvas = CreateWindowExW(WS_EX_CLIENTEDGE, L"LandslideCanvas", NULL, WS_CHILD | WS_VISIBLE, 0, 0, 400, 400, hwnd, NULL, GetModuleHandleW(NULL), NULL);
    g_app.h_status = make_ctrl(L"STATIC", L"就绪：请导入图像或拖拽文件夹至窗口（f=0 为自动估计焦距）", 0, 0, 0, 400, 20, hwnd, ID_STATUS_TXT, g_app.font_bold);
    g_app.h_prog = make_ctrl(PROGRESS_CLASSW, NULL, PBS_SMOOTH, 0, 0, 240, 22, hwnd, ID_PROGRESS, NULL);
    SendMessageW(g_app.h_prog, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
    g_app.h_log = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", NULL,
        WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
        0, 0, 400, 120, hwnd, (HMENU)ID_EDIT_LOG, GetModuleHandleW(NULL), NULL);
    SendMessageW(g_app.h_log, WM_SETFONT, (WPARAM)g_app.font_log, TRUE);
    append_log(L"滑坡 DIC 图像机位统一与对齐工具（C/C++ 原生精简版）已就绪。");
}

static LRESULT CALLBACK MainProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE:
        g_app.hwnd = hwnd;
        build_controls(hwnd);
        DragAcceptFiles(hwnd, TRUE);
        return 0;
    case WM_SIZE:
        layout_controls(LOWORD(lp), HIWORD(lp));
        canvas_fit_to_window();
        return 0;
    case WM_DROPFILES: {
        HDROP hd = (HDROP)wp;
        UINT cnt = DragQueryFileW(hd, 0xFFFFFFFF, NULL, 0);
        wchar_t *files[MAX_IMAGES];
        int nf = 0;
        for (UINT i = 0; i < cnt; ++i) {
            wchar_t p[1024];
            DragQueryFileW(hd, i, p, 1024);
            DWORD attr = GetFileAttributesW(p);
            if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
                load_folder_w(p, g_app.n_images > 0);
            } else if (is_supported_ext(p) && nf < MAX_IMAGES) {
                files[nf++] = _wcsdup(p);
            }
        }
        if (nf > 0) load_image_list(files, nf, g_app.n_images > 0);
        for (int i = 0; i < nf; ++i) free(files[i]);
        DragFinish(hd);
        return 0;
    }
    case WM_HSCROLL:
        if ((HWND)lp == g_app.h_slider && g_app.n_images > 0) {
            int pos = (int)SendMessageW(g_app.h_slider, TBM_GETPOS, 0, 0);
            if (pos != g_app.cur_index) {
                cancel_active_polygon(1);
                g_app.cur_index = pos;
                SendMessageW(g_app.h_list, LB_SETCURSEL, pos, 0);
                update_frame_label();
                InvalidateRect(g_app.canvas, NULL, FALSE);
            }
        }
        return 0;
    case WM_TIMER:
        if (wp == TIMER_BLINK && g_app.n_images >= 2) {
            g_app.cur_index = (g_app.cur_index + 1) % g_app.n_images;
            SendMessageW(g_app.h_list, LB_SETCURSEL, g_app.cur_index, 0);
            SendMessageW(g_app.h_slider, TBM_SETPOS, TRUE, g_app.cur_index);
            update_frame_label();
            InvalidateRect(g_app.canvas, NULL, FALSE);
        }
        return 0;
    case WM_APP_PROGRESS: {
        wchar_t *msg_w = (wchar_t *)lp;
        SendMessageW(g_app.h_prog, PBM_SETPOS, (WPARAM)wp, 0);
        if (msg_w) {
            SetWindowTextW(g_app.h_status, msg_w);
            free(msg_w);
        }
        return 0;
    }
    case WM_APP_LOG: {
        wchar_t *msg_w = (wchar_t *)lp;
        if (msg_w) {
            append_log(msg_w);
            free(msg_w);
        }
        return 0;
    }
    case WM_APP_DONE: {
        WorkerJob *job = (WorkerJob *)lp;
        if (g_app.worker) { WaitForSingleObject(g_app.worker, 2000); CloseHandle(g_app.worker); g_app.worker = NULL; }
        g_app.running = 0;
        EnableWindow(g_app.h_btn_run, TRUE);
        SetWindowTextW(g_app.h_btn_run, L"开始对齐并导出");
        if (job->ret == 0) {
            clear_result_state();
            g_app.result = job->res;
            g_app.has_result = 1;
            g_app.quality_current = 1;
            EnableWindow(g_app.h_btn_quality, TRUE);
            EnableWindow(g_app.h_btn_view_aligned, TRUE);
            EnableWindow(g_app.h_btn_view_ana, TRUE);
            EnableWindow(g_app.h_btn_open, TRUE);
            EnableWindow(g_app.h_btn_report, g_app.result.has_displacement_report);
            SetWindowTextW(g_app.h_status, g_app.result.summary);
            SendMessageW(g_app.h_prog, PBM_SETPOS, 100, 0);
            if (g_app.cur_index == g_app.ref_index && g_app.n_images >= 2) {
                g_app.cur_index = (g_app.ref_index == 0) ? 1 : 0;
                refresh_file_list();
            }
            g_app.view_mode = VIEW_ANAGLYPH;
            CheckRadioButton(hwnd, ID_VIEW_RAW, ID_VIEW_ANA, ID_VIEW_ANA);
            canvas_fit_to_window();
            MessageBoxW(hwnd, g_app.result.summary, L"对齐完成", MB_ICONINFORMATION);
        } else if (job->ret == 1) {
            SetWindowTextW(g_app.h_status, L"任务已取消");
            append_log(L"任务已取消。");
            align_free_result(&job->res);
        } else {
            SetWindowTextW(g_app.h_status, L"对齐失败，请检查日志");
            append_log(job->err);
            MessageBoxW(hwnd, job->err, L"对齐失败", MB_ICONERROR);
            align_free_result(&job->res);
        }
        for (int i = 0; i < job->cfg.n_images; ++i) free(job->paths[i]);
        free(job);
        return 0;
    }
    case WM_COMMAND: {
        int id = LOWORD(wp), code = HIWORD(wp);
        if ((id == ID_COMBO_MODE || id == ID_COMBO_FMT) && code == CBN_SELCHANGE) {
            invalidate_quality();
        } else if ((id == ID_EDIT_F || id == ID_EDIT_K1 || id == ID_EDIT_K2 || id == ID_EDIT_OUT) && code == EN_CHANGE) {
            invalidate_quality();
        } else if ((id == ID_CHK_ROI || id == ID_CHK_FULL || id == ID_CHK_ANA) && code == BN_CLICKED) {
            invalidate_quality();
        } else if (id == ID_BTN_OPEN_PROJECT) {
            open_project(hwnd);
        } else if (id == ID_BTN_SAVE_PROJECT) {
            save_project(hwnd);
        } else if (id == ID_BTN_QUALITY) {
            show_quality_diagnostics(hwnd);
        } else if (id == ID_BTN_REPORT_SETTINGS) {
            if (!g_app.running) show_report_settings(hwnd);
        } else if (id == ID_BTN_REPORT && g_app.has_result && g_app.result.has_displacement_report) {
            wchar_t file[1200];
            swprintf(file, 1200, L"%ls\\displacement_report.html", g_app.result.out_dir);
            if (GetFileAttributesW(file) != INVALID_FILE_ATTRIBUTES)
                ShellExecuteW(hwnd, L"open", file, NULL, NULL, SW_SHOWNORMAL);
            else MessageBoxW(hwnd, L"报告文件不存在，请重新执行导出。", L"报告不存在", MB_ICONWARNING);
        } else if (id == ID_LIST_FILES && code == LBN_SELCHANGE) {
            int sel = (int)SendMessageW(g_app.h_list, LB_GETCURSEL, 0, 0);
            if (sel >= 0 && sel < g_app.n_images) {
                cancel_active_polygon(1);
                g_app.cur_index = sel;
                SendMessageW(g_app.h_slider, TBM_SETPOS, TRUE, sel);
                update_frame_label();
                InvalidateRect(g_app.canvas, NULL, FALSE);
            }
        } else if (id == ID_BTN_IMPORT_FILES) {
            wchar_t *buf = (wchar_t *)calloc(32768, sizeof(wchar_t));
            OPENFILENAMEW ofn = {0};
            ofn.lStructSize = sizeof(ofn);
            ofn.hwndOwner = hwnd;
            ofn.lpstrFilter = L"图像文件 (*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp)\0*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp\0所有文件\0*.*\0";
            ofn.lpstrFile = buf;
            ofn.nMaxFile = 32768;
            ofn.Flags = OFN_ALLOWMULTISELECT | OFN_EXPLORER | OFN_FILEMUSTEXIST;
            if (GetOpenFileNameW(&ofn)) {
                wchar_t *p = buf;
                wchar_t *dir = p;
                p += wcslen(p) + 1;
                wchar_t *list[MAX_IMAGES];
                int nl = 0;
                if (!*p) {
                    list[nl++] = _wcsdup(dir);
                } else {
                    while (*p && nl < MAX_IMAGES) {
                        wchar_t full[1024];
                        wcsncpy(full, dir, 1020);
                        full[1020] = L'\0';
                        PathAppendW(full, p);
                        list[nl++] = _wcsdup(full);
                        p += wcslen(p) + 1;
                    }
                }
                load_image_list(list, nl, 0);
                for (int i = 0; i < nl; ++i) free(list[i]);
            }
            free(buf);
        } else if (id == ID_BTN_IMPORT_DIR) {
            BROWSEINFOW bi = {0};
            bi.hwndOwner = hwnd;
            bi.lpszTitle = L"选择包含待对齐图像的文件夹";
            bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
            LPITEMIDLIST pidl = SHBrowseForFolderW(&bi);
            if (pidl) {
                wchar_t folder[1024];
                if (SHGetPathFromIDListW(pidl, folder)) load_folder_w(folder, 0);
                CoTaskMemFree(pidl);
            }
        } else if (id == ID_BTN_CLEAR_LIST) {
            clear_all_images();
            refresh_file_list();
            InvalidateRect(g_app.canvas, NULL, FALSE);
        } else if (id == ID_BTN_SET_REF && g_app.n_images > 0) {
            if (g_app.ref_index != g_app.cur_index) reset_calibration();
            g_app.ref_index = g_app.cur_index;
            clear_result_state();
            refresh_file_list();
            InvalidateRect(g_app.canvas, NULL, FALSE);
        } else if (id == ID_BTN_MOVE_UP && g_app.cur_index > 0) {
            int i = g_app.cur_index;
            wchar_t *tp = g_app.img_paths[i]; g_app.img_paths[i] = g_app.img_paths[i - 1]; g_app.img_paths[i - 1] = tp;
            AlignPreviewImg ti = g_app.raw_cache[i]; g_app.raw_cache[i] = g_app.raw_cache[i - 1]; g_app.raw_cache[i - 1] = ti;
            if (g_app.ref_index == i) g_app.ref_index = i - 1;
            else if (g_app.ref_index == i - 1) g_app.ref_index = i;
            g_app.cur_index = i - 1;
            clear_result_state(); refresh_file_list();
        } else if (id == ID_BTN_MOVE_DN && g_app.cur_index < g_app.n_images - 1) {
            int i = g_app.cur_index;
            wchar_t *tp = g_app.img_paths[i]; g_app.img_paths[i] = g_app.img_paths[i + 1]; g_app.img_paths[i + 1] = tp;
            AlignPreviewImg ti = g_app.raw_cache[i]; g_app.raw_cache[i] = g_app.raw_cache[i + 1]; g_app.raw_cache[i + 1] = ti;
            if (g_app.ref_index == i) g_app.ref_index = i + 1;
            else if (g_app.ref_index == i + 1) g_app.ref_index = i;
            g_app.cur_index = i + 1;
            clear_result_state(); refresh_file_list();
        } else if (id == ID_BTN_REMOVE && g_app.n_images > 0) {
            int i = g_app.cur_index;
            if (i == g_app.ref_index) reset_calibration();
            free(g_app.img_paths[i]);
            align_free_preview(&g_app.raw_cache[i]);
            for (int j = i; j < g_app.n_images - 1; ++j) {
                g_app.img_paths[j] = g_app.img_paths[j + 1];
                g_app.raw_cache[j] = g_app.raw_cache[j + 1];
            }
            g_app.n_images--;
            g_app.img_paths[g_app.n_images] = NULL;
            memset(&g_app.raw_cache[g_app.n_images], 0, sizeof(AlignPreviewImg));
            if (g_app.ref_index >= g_app.n_images) g_app.ref_index = g_app.n_images > 0 ? g_app.n_images - 1 : 0;
            clear_result_state(); refresh_file_list(); InvalidateRect(g_app.canvas, NULL, FALSE);
        } else if (id == ID_SHAPE_RECT || id == ID_SHAPE_POLY) {
            cancel_active_polygon(1);
            g_app.shape_mode = (id == ID_SHAPE_POLY) ? SHAPE_POLY : SHAPE_RECT;
            if (g_app.shape_mode == SHAPE_POLY) {
                SetWindowTextW(g_app.h_status, L"已切换为多边形模式：选择主体区/水印屏蔽/干扰屏蔽后在参考帧左键加点，首点/双击/右键/Enter 闭合。");
            } else {
                SetWindowTextW(g_app.h_status, L"已切换为矩形拖拽模式。");
            }
        } else if (id >= ID_DRAW_PAN && id <= ID_DRAW_ROI) {
            cancel_active_polygon(1);
            g_app.draw_mode = (DrawMode)(id - ID_DRAW_PAN);
            if (g_app.draw_mode != DRAW_PAN) {
                g_app.view_mode = VIEW_RAW;
                CheckRadioButton(hwnd, ID_VIEW_RAW, ID_VIEW_ANA, ID_VIEW_RAW);
                if (g_app.cur_index != g_app.ref_index && g_app.n_images > 0) {
                    g_app.cur_index = g_app.ref_index;
                    refresh_file_list();
                }
                if (is_poly_draw_active_mode()) {
                    SetWindowTextW(g_app.h_status, L"多边形绘制：左键加点，点击首点/双击/右键/Enter 闭合，Backspace 撤点，Esc 取消。");
                }
                InvalidateRect(g_app.canvas, NULL, FALSE);
            }
        } else if (id == ID_BTN_DEF_BOXES) {
            apply_default_boxes(0);
        } else if (id == ID_BTN_UNDO_MASK) {
            invalidate_quality();
            if (g_app.poly_active) {
                undo_active_polygon_vertex();
            } else if (g_app.n_mask_hist > 0) {
                int last = g_app.mask_hist[--g_app.n_mask_hist];
                if (last == 0 && g_app.n_sensor > 0) {
                    g_app.n_sensor--;
                    append_log(L"已撤销上一个固定水印屏蔽区。");
                } else if (last == 1 && g_app.n_scene > 0) {
                    g_app.n_scene--;
                    append_log(L"已撤销上一个场景干扰屏蔽区。");
                }
                InvalidateRect(g_app.canvas, NULL, FALSE);
            } else {
                SetWindowTextW(g_app.h_status, L"没有可撤销的屏蔽区。");
            }
        } else if (id == ID_BTN_CLR_MASKS) {
            invalidate_quality();
            cancel_active_polygon(1);
            g_app.n_sensor = 0; g_app.n_scene = 0; g_app.n_mask_hist = 0;
            append_log(L"已清空水印与场景干扰屏蔽区。");
            InvalidateRect(g_app.canvas, NULL, FALSE);
        } else if (id == ID_BTN_AUTO_ROI) {
            invalidate_quality();
            g_app.has_roi = 0;
            append_log(L"已重置为自动零黑边 ROI。");
            InvalidateRect(g_app.canvas, NULL, FALSE);
        } else if (id == ID_BTN_BROWSE_OUT) {
            BROWSEINFOW bi = {0};
            bi.hwndOwner = hwnd;
            bi.lpszTitle = L"选择导出目录";
            bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
            LPITEMIDLIST pidl = SHBrowseForFolderW(&bi);
            if (pidl) {
                wchar_t folder[1024];
                if (SHGetPathFromIDListW(pidl, folder)) SetWindowTextW(g_app.h_edit_out, folder);
                CoTaskMemFree(pidl);
            }
        } else if (id == ID_BTN_RUN) {
            start_or_cancel();
        } else if (id == ID_BTN_OPEN_OUT) {
            const wchar_t *dir = g_app.has_result ? g_app.result.out_dir : NULL;
            wchar_t ed[1024];
            if (!dir || !dir[0]) { GetWindowTextW(g_app.h_edit_out, ed, 1024); dir = ed; }
            if (dir && dir[0]) ShellExecuteW(hwnd, L"open", dir, NULL, NULL, SW_SHOWNORMAL);
        } else if (id == ID_VIEW_RAW || id == ID_VIEW_ALIGNED || id == ID_VIEW_ANA) {
            cancel_active_polygon(1);
            g_app.view_mode = (ViewMode)(id - ID_VIEW_RAW);
            canvas_fit_to_window();
        } else if (id == ID_BTN_BLINK) {
            if (!g_app.blinking && g_app.n_images >= 2) {
                g_app.blinking = 1;
                SetTimer(hwnd, TIMER_BLINK, 850, NULL);
                SetWindowTextW(g_app.h_btn_blink, L"停止");
            } else {
                g_app.blinking = 0;
                KillTimer(hwnd, TIMER_BLINK);
                SetWindowTextW(g_app.h_btn_blink, L"轮播");
            }
        } else if (id == ID_BTN_FIT) {
            canvas_fit_to_window();
        } else if (id == ID_BTN_100) {
            g_app.zoom = 1.0;
            g_app.pan_x = 0.0; g_app.pan_y = 0.0;
            InvalidateRect(g_app.canvas, NULL, FALSE);
        }
        return 0;
    }
    case WM_DESTROY:
        if (g_app.worker) {
            InterlockedExchange(&g_app.cancel_flag, 1);
            WaitForSingleObject(g_app.worker, 3000);
            CloseHandle(g_app.worker);
            g_app.worker = NULL;
        }
        clear_all_images();
        invalidate_dib_cache();
        DeleteObject(g_app.font_ui);
        DeleteObject(g_app.font_bold);
        DeleteObject(g_app.font_log);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

/* ---------------- CLI Mode ---------------- */

static void cli_prog(int pct, const wchar_t *msg, void *ud) {
    (void)ud;
    fwprintf(stdout, L"[%3d%%] %ls\n", pct, msg ? msg : L"");
    fflush(stdout);
}

static void cli_log(const wchar_t *msg, void *ud) {
    (void)ud;
    fwprintf(stdout, L"%ls\n", msg ? msg : L"");
    fflush(stdout);
}

static int run_cli_mode(const wchar_t *in_dir, const wchar_t *out_dir, int mode, const wchar_t *poly_file, int ref_idx, int clear_masks) {
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        freopen("CONOUT$", "w", stdout);
        freopen("CONOUT$", "w", stderr);
    }
    wchar_t pattern[1024];
    wcsncpy(pattern, in_dir, 1020); pattern[1020] = L'\0';
    PathAppendW(pattern, L"*.*");
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    if (hf == INVALID_HANDLE_VALUE) {
        fwprintf(stderr, L"Failed to open input dir: %ls\n", in_dir);
        return 2;
    }
    wchar_t *paths[MAX_IMAGES];
    int n = 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        wchar_t full[1024];
        wcsncpy(full, in_dir, 1020); full[1020] = L'\0';
        PathAppendW(full, fd.cFileName);
        if (is_supported_ext(full) && n < MAX_IMAGES) {
            paths[n++] = _wcsdup(full);
        }
    } while (FindNextFileW(hf, &fd));
    FindClose(hf);
    if (n < 2) {
        fwprintf(stderr, L"Need >= 2 images in %ls (found %d)\n", in_dir, n);
        for (int i = 0; i < n; ++i) free(paths[i]);
        return 3;
    }
    qsort(paths, (size_t)n, sizeof(wchar_t *), cmp_path_ptr);

    int ow = 0, oh = 0;
    AlignPreviewImg tmp = {0};
    align_load_preview_rgb_w(paths[0], 64, &ow, &oh, &tmp);
    align_free_preview(&tmp);

    AlignConfigC *cfg = (AlignConfigC *)calloc(1, sizeof(AlignConfigC));
    cfg->n_images = n;
    cfg->image_paths = (const wchar_t **)paths;
    if (ref_idx < 0) ref_idx = 0;
    if (ref_idx >= n) ref_idx = n - 1;
    cfg->ref_index = ref_idx;
    cfg->mode = mode;

    AlignBox def_sub, def_sen[ALIGN_MAX_MASKS], def_scn[ALIGN_MAX_MASKS];
    int def_ns = 0, def_nc = 0;
    align_default_boxes(ow, oh, &def_sub, def_sen, &def_ns, def_scn, &def_nc);
    align_box_to_polygon(def_sub, &cfg->subject_poly);
    cfg->has_subject = 1;
    if (clear_masks) {
        cfg->n_sensor_masks = 0;
        cfg->n_scene_masks = 0;
    } else {
        cfg->n_sensor_masks = def_ns;
        for (int i = 0; i < def_ns; ++i) align_box_to_polygon(def_sen[i], &cfg->sensor_masks[i]);
        cfg->n_scene_masks = def_nc;
        for (int i = 0; i < def_nc; ++i) align_box_to_polygon(def_scn[i], &cfg->scene_masks[i]);
    }

    if (poly_file && poly_file[0]) {
        g_app.orig_w = ow;
        g_app.orig_h = oh;
        g_app.subject_poly = cfg->subject_poly;
        g_app.has_subject = 1;
        g_app.n_sensor = cfg->n_sensor_masks;
        memcpy(g_app.sensor_polys, cfg->sensor_masks, sizeof(g_app.sensor_polys));
        g_app.n_scene = cfg->n_scene_masks;
        memcpy(g_app.scene_polys, cfg->scene_masks, sizeof(g_app.scene_polys));
        if (load_poly_file_w(poly_file, ow, oh) == 0) {
            cfg->subject_poly = g_app.subject_poly;
            cfg->has_subject = g_app.has_subject;
            cfg->n_sensor_masks = g_app.n_sensor;
            memcpy(cfg->sensor_masks, g_app.sensor_polys, sizeof(cfg->sensor_masks));
            cfg->n_scene_masks = g_app.n_scene;
            memcpy(cfg->scene_masks, g_app.scene_polys, sizeof(cfg->scene_masks));
            fwprintf(stdout, L"Loaded polygons from %ls (subject=%d pts, sensor=%d, scene=%d)\n",
                     poly_file, cfg->subject_poly.n_pts, cfg->n_sensor_masks, cfg->n_scene_masks);
        } else {
            fwprintf(stderr, L"Failed to load poly file: %ls\n", poly_file);
        }
    }

    cfg->f_init = 0.0;
    cfg->k1_init = -0.09;
    cfg->k2_init = 0.005;
    cfg->output_dir = out_dir;
    cfg->export_format = ALIGN_FMT_PNG;
    cfg->export_full = 1;
    cfg->export_roi = 1;
    cfg->export_anaglyph = 1;
    cfg->export_metadata = 1;
    cfg->export_displacement = 1;

    AlignResultC res = {0};
    wchar_t err[512] = {0};
    int rc = align_run_c(cfg, cli_prog, cli_log, NULL, NULL, &res, err, 512);
    if (rc != 0) fwprintf(stderr, L"ERROR (%d): %ls\n", rc, err);
    align_free_result(&res);
    free(cfg);
    for (int i = 0; i < n; ++i) free(paths[i]);
    return rc;
}

static int save_window_screenshot(HWND hwnd, const wchar_t *png_path) {
    RECT rc;
    GetWindowRect(hwnd, &rc);
    int w = rc.right - rc.left, h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) return -1;
    HDC scr = GetDC(NULL);
    HDC mem = CreateCompatibleDC(scr);
    BITMAPINFO bmi;
    ZeroMemory(&bmi, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    void *bits = NULL;
    HBITMAP bmp = CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    HBITMAP old = (HBITMAP)SelectObject(mem, bmp);
    PrintWindow(hwnd, mem, PW_RENDERFULLCONTENT);
    int rc_save = align_save_bgra_png_w(png_path, (const unsigned char *)bits, w, h);
    SelectObject(mem, old);
    DeleteObject(bmp);
    DeleteDC(mem);
    ReleaseDC(NULL, scr);
    return rc_save;
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, LPWSTR lpCmd, int nShow) {
    g_app.export_displacement = 1;
    (void)hPrev; (void)lpCmd;
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    int is_cli = 0, mode = ALIGN_MODE_3D_SURFACE, ref_idx = 0, clear_masks = 0;
    const wchar_t *in_dir = NULL, *out_dir = NULL, *shot_path = NULL, *poly_file = NULL;
    for (int i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--cli") == 0) is_cli = 1;
        else if (wcscmp(argv[i], L"--input") == 0 && i + 1 < argc) in_dir = argv[++i];
        else if (wcscmp(argv[i], L"--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (wcscmp(argv[i], L"--poly-file") == 0 && i + 1 < argc) poly_file = argv[++i];
        else if (wcscmp(argv[i], L"--ref") == 0 && i + 1 < argc) ref_idx = _wtoi(argv[++i]);
        else if (wcscmp(argv[i], L"--clear-masks") == 0) clear_masks = 1;
        else if (wcscmp(argv[i], L"--mode") == 0 && i + 1 < argc) {
            i++;
            if (wcscmp(argv[i], L"2d") == 0) mode = ALIGN_MODE_2D_HOMOGRAPHY;
        } else if (wcscmp(argv[i], L"--screenshot") == 0 && i + 1 < argc) shot_path = argv[++i];
    }

    if (is_cli && in_dir && out_dir) {
        int rc = run_cli_mode(in_dir, out_dir, mode, poly_file, ref_idx, clear_masks);
        LocalFree(argv);
        return rc;
    }

    INITCOMMONCONTROLSEX icc = { sizeof(icc), ICC_PROGRESS_CLASS | ICC_BAR_CLASSES };
    InitCommonControlsEx(&icc);
    CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);

    WNDCLASSEXW wc_c = { sizeof(wc_c) };
    wc_c.lpfnWndProc = CanvasProc;
    wc_c.hInstance = hInst;
    wc_c.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc_c.lpszClassName = L"LandslideCanvas";
    wc_c.style = CS_DBLCLKS;
    RegisterClassExW(&wc_c);

    WNDCLASSEXW wc = { sizeof(wc) };
    wc.lpfnWndProc = MainProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    wc.lpszClassName = L"LandslideAlignerMain";
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(
        0, L"LandslideAlignerMain",
        L"滑坡 DIC 图像机位统一与对齐工具（C/C++ 精简独立版）",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, 1380, 880,
        NULL, NULL, hInst, NULL
    );
    ShowWindow(hwnd, nShow);
    UpdateWindow(hwnd);

    if (in_dir) {
        load_folder_w(in_dir, 0);
        if (poly_file && g_app.orig_w > 0 && g_app.orig_h > 0) {
            load_poly_file_w(poly_file, g_app.orig_w, g_app.orig_h);
            SendMessageW(g_app.h_shape_btns[0], BM_SETCHECK, BST_UNCHECKED, 0);
            SendMessageW(g_app.h_shape_btns[1], BM_SETCHECK, BST_CHECKED, 0);
            g_app.shape_mode = SHAPE_POLY;
            SendMessageW(g_app.h_draw_btns[0], BM_SETCHECK, BST_UNCHECKED, 0);
            SendMessageW(g_app.h_draw_btns[1], BM_SETCHECK, BST_CHECKED, 0);
            g_app.draw_mode = DRAW_SUBJECT;
        }
        UpdateWindow(hwnd);
    }
    if (shot_path) {
        MSG m;
        for (int k = 0; k < 20; ++k) {
            while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE)) { TranslateMessage(&m); DispatchMessageW(&m); }
            Sleep(15);
        }
        save_window_screenshot(hwnd, shot_path);
        DestroyWindow(hwnd);
        LocalFree(argv);
        CoUninitialize();
        return 0;
    }

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        if (g_app.draw_mode == DRAW_CALIBRATION && msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE) {
            g_app.draw_mode = DRAW_PAN;
            g_app.dragging_box = 0;
            ReleaseCapture();
            InvalidateRect(g_app.canvas, NULL, FALSE);
            continue;
        }
        if (g_app.poly_active && msg.message == WM_KEYDOWN) {
            if (msg.wParam == VK_ESCAPE) {
                cancel_active_polygon(0);
                continue;
            } else if (msg.wParam == VK_RETURN) {
                finish_active_polygon();
                continue;
            } else if (msg.wParam == VK_BACK) {
                undo_active_polygon_vertex();
                continue;
            }
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    LocalFree(argv);
    CoUninitialize();
    return (int)msg.wParam;
}
