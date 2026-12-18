#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <ImageIO/ImageIO.h>
#import <CoreText/CoreText.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#include <CommonCrypto/CommonDigest.h>
#include <stdbool.h>
#include <string.h>

typedef bool (*CancelCheck)(const void *);

@interface AgentComputer : NSObject
@property(nonatomic) pid_t inspectedPID;
@property(nonatomic) pid_t framePID;
@property(nonatomic) bool menuBar;
@property(nonatomic, copy) NSString *inspection;
@property(nonatomic, strong) NSArray *controls;
@property(nonatomic, strong) id inspectedWindow;
@property(nonatomic, copy) NSString *frame;

@property(nonatomic) CGDirectDisplayID display;
@property(nonatomic) CGRect displayBounds;
@property(nonatomic) size_t width;
@property(nonatomic) size_t height;
@property(nonatomic, strong) id frameImage;
@property(nonatomic, strong) id visualImage;
@property(nonatomic) CGRect visualRegion;
@property(nonatomic) CGRect visualBounds;
@property(nonatomic) CGDirectDisplayID visualDisplay;
@property(nonatomic) pid_t visualPID;
@property(nonatomic) size_t visualWidth;
@property(nonatomic) size_t visualHeight;
@end
@implementation AgentComputer
@end

static NSDictionary *fail(NSString *message) {
    return @{@"error": message};
}

static id readAttribute(AXUIElementRef element, CFStringRef name, bool *incomplete) {
    if (!element) return nil;
    CFTypeRef value = NULL;
    AXError error = AXUIElementCopyAttributeValue(element, name, &value);
    if (error == kAXErrorSuccess) return CFBridgingRelease(value);
    if (incomplete && error != kAXErrorAttributeUnsupported && error != kAXErrorNoValue) *incomplete = true;
    return nil;
}

static id attribute(AXUIElementRef element, CFStringRef name) {
    return readAttribute(element, name, NULL);
}

static AXUIElementRef element(id value) {
    if (value && CFGetTypeID((__bridge CFTypeRef)value) == AXUIElementGetTypeID()) {
        return (__bridge AXUIElementRef)value;
    }
    return NULL;
}

static NSString *label(id value) {
    if (![value isKindOfClass:NSString.class]) return @"";
    NSString *s = value;
    if (s.length <= 100) return s;
    return [[s substringToIndex:[s rangeOfComposedCharacterSequenceAtIndex:99].location] stringByAppendingString:@"…"];
}

static bool sameElement(id first, id second) {
    return first && second && CFEqual((__bridge CFTypeRef)first, (__bridge CFTypeRef)second);
}

static id focusedWindow(AXUIElementRef app) {
    id window = attribute(app, kAXFocusedWindowAttribute);
    return element(window) ? window : nil;
}

static pid_t frontPID(void) {
    return NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier;
}

static NSDictionary *appInfo(NSRunningApplication *app) {
    return @{@"bundle_id": app.bundleIdentifier ?: @"", @"name": label(app.localizedName), @"pid": @(app.processIdentifier)};
}

static NSDictionary *openApp(NSString *bundleID, CancelCheck cancelled, const void *context) {
    NSWorkspace *workspace = NSWorkspace.sharedWorkspace;
    NSURL *url = [workspace URLForApplicationWithBundleIdentifier:bundleID];
    if (!url) return fail(@"No installed app with that bundle ID");
    if (cancelled(context)) return fail(@"computer call cancelled");
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    __block NSRunningApplication *opened;
    __block NSError *launchError;
    NSWorkspaceOpenConfiguration *config = [NSWorkspaceOpenConfiguration configuration];
    config.activates = YES;
    void (^completion)(NSRunningApplication *, NSError *) = ^(NSRunningApplication *app, NSError *error) {
        opened = app;
        launchError = error;
        dispatch_semaphore_signal(ready);
    };
    // Finder can acknowledge a reopen without focusing if it has no window.
    if ([bundleID isEqual:@"com.apple.finder"]) {
        NSURL *home = [NSURL fileURLWithPath:NSHomeDirectoryForUser(NSUserName()) ?: NSHomeDirectory() isDirectory:YES];
        [workspace openURLs:@[home] withApplicationAtURL:url configuration:config completionHandler:completion];
    } else {
        [workspace openApplicationAtURL:url configuration:config completionHandler:completion];
    }
    for (int i = 0; i < 75; i++) {
        if (cancelled(context)) return fail(@"computer call cancelled; macOS may already have opened the app");
        if (dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 40 * NSEC_PER_MSEC)) != 0) continue;
        if (!opened) return fail(launchError.localizedDescription ?: @"Could not open app");
        for (int attempt = 0; attempt < 25 && !cancelled(context); attempt++) {
            if (frontPID() == opened.processIdentifier) return @{@"opened": appInfo(opened), @"frontmost": @YES};
            [NSThread sleepForTimeInterval:0.04];
        }
        if (cancelled(context)) return fail(@"computer call cancelled; macOS may already have opened the app");
        return @{@"opened": appInfo(opened), @"frontmost": @NO,
                 @"note": @"macOS opened the app but did not confirm foreground activation; check status before using input"};
    }
    return fail(@"App launch did not confirm; check status before retrying");
}

static CGDirectDisplayID builtInDisplay(void) {
    CGDirectDisplayID displays[32];
    uint32_t count = 0;
    if (CGGetActiveDisplayList(32, displays, &count) == kCGErrorSuccess) {
        for (uint32_t i = 0; i < count; i++) {
            if (CGDisplayIsBuiltin(displays[i])) return displays[i];
        }
    }
    return kCGNullDirectDisplay;
}

static void clearInspection(AgentComputer *computer) {
    // Keep the observed PID and AX root across input, not the numeric handles.
    computer.inspection = nil;
    computer.controls = nil;
}

static void clearFrame(AgentComputer *computer) {
    computer.frame = nil;
    computer.frameImage = nil;
}

static void clearSnapshots(AgentComputer *computer) {
    clearInspection(computer);
    clearFrame(computer);
}

static bool matchesToken(id token, NSString *current) {
    return [token isKindOfClass:NSString.class] && [token isEqual:current];
}

enum { gridStep = 50, gridLabelStep = 100 };

static void drawGridLabel(CGContextRef ctx, CTFontRef font, size_t value, CGFloat x, CGFloat y) {
    NSDictionary *attributes = @{
        (__bridge NSString *)kCTFontAttributeName: (__bridge id)font,
        (__bridge NSString *)kCTForegroundColorAttributeName: (__bridge id)CGColorGetConstantColor(kCGColorWhite),
    };
    NSAttributedString *text = [[NSAttributedString alloc] initWithString:[NSString stringWithFormat:@"%zu", value] attributes:attributes];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text);
    CGFloat width = ceil(CTLineGetTypographicBounds(line, NULL, NULL, NULL));
    CGContextSetRGBFillColor(ctx, 0, 0, 0, 0.88);
    CGContextFillRect(ctx, CGRectMake(x - 2, y - 2, width + 4, 17));
    CGContextSetTextPosition(ctx, x, y);
    CTLineDraw(line, ctx);
    CFRelease(line);
}

// Keep the captured image's dimensions and origin: only its pixels change.
static CGImageRef createGridImage(CGImageRef image) CF_RETURNS_RETAINED {
    size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    CGColorSpaceRef color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!color) return NULL;
    CGContextRef ctx = CGBitmapContextCreate(NULL, width, height, 8, 0, color, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(color);
    if (!ctx) return NULL;
    CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), image);
    // Quartz's origin is bottom-left; returned screenshot coordinates start at top-left.
    for (int major = 0; major <= 1; major++) {
        for (size_t x = gridStep; x < width; x += gridStep) {
            if ((x % gridLabelStep == 0) != major) continue;
            CGContextMoveToPoint(ctx, x + 0.5, 0);
            CGContextAddLineToPoint(ctx, x + 0.5, height);
        }
        for (size_t y = gridStep; y < height; y += gridStep) {
            if ((y % gridLabelStep == 0) != major) continue;
            CGContextMoveToPoint(ctx, 0, height - y - 0.5);
            CGContextAddLineToPoint(ctx, width, height - y - 0.5);
        }
        CGContextSetRGBStrokeColor(ctx, 1, 1, 1, major ? 0.8 : 0.35);
        CGContextSetLineWidth(ctx, 1);
        CGContextSetShadowWithColor(ctx, CGSizeMake(0, 0), 2, CGColorGetConstantColor(kCGColorBlack));
        CGContextStrokePath(ctx);
    }
    CGContextSetShadowWithColor(ctx, CGSizeZero, 0, NULL);
    CTFontRef font = CTFontCreateWithName(CFSTR("Menlo-Bold"), 13, NULL);
    for (size_t x = 0; x + 38 < width; x += gridLabelStep) {
        drawGridLabel(ctx, font, x, x + 4, height - 16);
        drawGridLabel(ctx, font, x, x + 4, 5);
    }
    for (size_t y = gridLabelStep; y + 20 < height; y += gridLabelStep) {
        drawGridLabel(ctx, font, y, 4, height - y - 15);
        drawGridLabel(ctx, font, y, width - 39, height - y - 15);
    }
    CFRelease(font);
    CGImageRef annotated = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    return annotated;
}

static NSDictionary *encodeFrame(AgentComputer *computer, CGImageRef image, bool grid,
                                 pid_t pid, CGDirectDisplayID display, CGRect bounds) {
    CGImageRef annotated = grid ? createGridImage(image) : NULL;
    if (grid && !annotated) return fail(@"could not draw screenshot coordinate grid");
    NSMutableData *data = [NSMutableData data];
    CGImageDestinationRef encoder = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)data, CFSTR("public.jpeg"), 1, NULL);
    bool encoded = false;
    if (encoder) {
        NSDictionary *options = @{(__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @0.83};
        CGImageDestinationAddImage(encoder, annotated ?: image, (__bridge CFDictionaryRef)options);
        encoded = CGImageDestinationFinalize(encoder);
        CFRelease(encoder);
    }
    if (annotated) CGImageRelease(annotated);
    if (!encoded) return fail(@"could not encode the display capture");
    NSRunningApplication *front = NSWorkspace.sharedWorkspace.frontmostApplication;
    if (front.processIdentifier != pid || builtInDisplay() != display || !CGRectEqualToRect(bounds, CGDisplayBounds(display))) {
        return fail(@"app or display changed during capture; take a new screenshot");
    }
    computer.frame = NSUUID.UUID.UUIDString;
    computer.frameImage = (__bridge id)image;
    computer.framePID = pid;
    computer.display = display;
    computer.displayBounds = bounds;
    computer.width = CGImageGetWidth(image);
    computer.height = CGImageGetHeight(image);
    NSMutableDictionary *result = [@{@"jpeg": [data base64EncodedStringWithOptions:0],
                                     @"width": @(computer.width), @"height": @(computer.height),
                                     @"frame": computer.frame, @"display": @"built-in",
                                     @"frontmost_app": appInfo(front)} mutableCopy];
    if (grid) result[@"grid"] = @{@"step": @(gridStep), @"label_step": @(gridLabelStep), @"origin": @"top-left"};
    return result;
}

// Retain the raw image for pixel comparisons. Encode only the frame sent to the model.
API_AVAILABLE(macos(14.0))
static NSDictionary *capture(CGDirectDisplayID displayID, NSUInteger timeout, CancelCheck cancelled, const void *context) {
    __block NSDictionary *result;
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + timeout * NSEC_PER_MSEC;
    [SCShareableContent getShareableContentWithCompletionHandler:^(SCShareableContent *content, NSError *error) {
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= deadline) {
            dispatch_semaphore_signal(ready);
            return;
        }
        SCDisplay *display = nil;
        for (SCDisplay *candidate in content.displays) {
            if (candidate.displayID == displayID) { display = candidate; break; }
        }
        if (!display) {
            result = fail(error ? [@"ScreenCaptureKit: " stringByAppendingString:error.localizedDescription]
                                : @"ScreenCaptureKit could not find the built-in display");
            dispatch_semaphore_signal(ready);
            return;
        }
        SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:display excludingWindows:@[]];
        SCStreamConfiguration *config = [SCStreamConfiguration new];
        double scale = fmin(filter.pointPixelScale, 1600.0 / fmax(display.width, display.height));
        config.width = (size_t)fmax(1, round(display.width * scale));
        config.height = (size_t)fmax(1, round(display.height * scale));
        config.showsCursor = NO;
        [SCScreenshotManager captureImageWithFilter:filter configuration:config completionHandler:^(CGImageRef image, NSError *captureError) {
            result = image ? @{@"image": (__bridge id)image}
                           : fail(captureError ? [@"ScreenCaptureKit: " stringByAppendingString:captureError.localizedDescription]
                                               : @"ScreenCaptureKit returned no frame");
            dispatch_semaphore_signal(ready);
        }];
    }];
    for (;;) {
        if (cancelled(context)) return fail(@"computer call cancelled");
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now >= deadline) return fail(@"timed out waiting for ScreenCaptureKit");
        if (dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, MIN(deadline - now, 65 * NSEC_PER_MSEC))) == 0) {
            return result ?: fail(@"timed out waiting for ScreenCaptureKit");
        }
    }
}

static NSDictionary *screenshot(AgentComputer *computer, pid_t pid, bool grid, CancelCheck cancelled, const void *context) {
    clearFrame(computer);
    if (!CGPreflightScreenCaptureAccess()) return fail(@"Screen Recording permission is required; enable it in System Settings → Privacy & Security, then restart the terminal if prompted");
    CGDirectDisplayID display = builtInDisplay();
    if (display == kCGNullDirectDisplay) return fail(@"there is no active built-in display");
    CGRect bounds = CGDisplayBounds(display);
    if (@available(macOS 14.0, *)) {
        NSDictionary *result = capture(display, 8000, cancelled, context);
        if (result[@"error"]) return result;
        return encodeFrame(computer, (__bridge CGImageRef)result[@"image"], grid, pid, display, bounds);
    }
    return fail(@"whole-display screenshots require macOS 14 or later");
}

static NSString *regionHash(CGImageRef image, CGRect region) {
    CGImageRef crop = CGImageCreateWithImageInRect(image, region);
    if (!crop) return nil;
    size_t width = CGImageGetWidth(crop), height = CGImageGetHeight(crop);
    CGColorSpaceRef color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = color ? CGBitmapContextCreate(NULL, width, height, 8, width * 4,
                                                     color, (CGBitmapInfo)kCGImageAlphaPremultipliedLast) : NULL;
    if (color) CGColorSpaceRelease(color);
    NSMutableData *digest = nil;
    if (ctx) {
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), crop);
        digest = [NSMutableData dataWithLength:CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(CGBitmapContextGetData(ctx), (CC_LONG)(width * height * 4), digest.mutableBytes);
        CGContextRelease(ctx);
    }
    CGImageRelease(crop);
    return [digest base64EncodedStringWithOptions:0];
}

static NSDictionary *visualObservation(AgentComputer *computer, NSString *action, NSDictionary *args,
                                        NSRunningApplication *front, CancelCheck cancelled, const void *context) {
    pid_t pid = front.processIdentifier;
    CGDirectDisplayID display = builtInDisplay();
    CGRect bounds = display == kCGNullDirectDisplay ? CGRectZero : CGDisplayBounds(display);
    if ([action isEqual:@"visual_begin"]) {
        if (![front.bundleIdentifier isEqual:args[@"bundle_id"]] || pid != computer.framePID || display != computer.display ||
            !CGRectEqualToRect(bounds, computer.displayBounds) || !matchesToken(args[@"frame"], computer.frame)) {
            return fail(@"visual wait requires the latest frame in the expected foreground app and display");
        }
        if (!CGPreflightScreenCaptureAccess()) {
            return fail(@"Screen Recording permission is required for a visual wait");
        }
        NSDictionary *r = args[@"region"];
        CGRect region = CGRectMake([r[@"x"] doubleValue], [r[@"y"] doubleValue], [r[@"width"] doubleValue], [r[@"height"] doubleValue]);
        if (!CGRectContainsRect(CGRectMake(0, 0, computer.width, computer.height), region)) {
            return fail(@"visual wait region falls outside the screenshot");
        }
        NSString *hash = regionHash((__bridge CGImageRef)computer.frameImage, region);
        if (!hash) return fail(@"could not sample visual wait baseline");
        computer.visualRegion = region;
        computer.visualPID = pid;
        computer.visualDisplay = display;
        computer.visualBounds = bounds;
        computer.visualWidth = computer.width;
        computer.visualHeight = computer.height;
        return @{@"hash": hash};
    }
    clearFrame(computer);
    if (pid != computer.visualPID || display != computer.visualDisplay || !CGRectEqualToRect(bounds, computer.visualBounds)) {
        return fail(@"foreground app or display changed during visual wait");
    }
    if ([action isEqual:@"visual_finish"]) {
        if (!computer.visualImage) return fail(@"no fresh screenshot during visual wait");
        return encodeFrame(computer, (__bridge CGImageRef)computer.visualImage, [args[@"grid"] isEqual:@YES], pid, display, bounds);
    }
    if (@available(macOS 14.0, *)) {
        NSDictionary *result = capture(display, [args[@"timeout_ms"] unsignedIntegerValue], cancelled, context);
        if (result[@"error"]) return result;
        CGImageRef image = (__bridge CGImageRef)result[@"image"];
        if (frontPID() != pid || builtInDisplay() != display || !CGRectEqualToRect(bounds, CGDisplayBounds(display)) ||
            CGImageGetWidth(image) != computer.visualWidth || CGImageGetHeight(image) != computer.visualHeight) {
            return fail(@"app or display changed during visual capture");
        }
        NSString *hash = regionHash(image, computer.visualRegion);
        if (!hash) return fail(@"could not sample visual wait region");
        computer.visualImage = result[@"image"];
        return @{@"hash": hash};
    }
    return fail(@"visual waits require macOS 14 or later");
}

static NSArray *actionNames(AXUIElementRef control) {
    CFArrayRef actions = NULL;
    if (AXUIElementCopyActionNames(control, &actions) != kAXErrorSuccess) return nil;
    return CFBridgingRelease(actions);
}

static NSString *controlName(AXUIElementRef ref, NSString *role, bool *incomplete) {
    id name = readAttribute(ref, kAXTitleAttribute, incomplete);
    if (!label(name).length) name = readAttribute(ref, kAXDescriptionAttribute, incomplete);
    if (!label(name).length && [role isEqual:@"AXStaticText"]) name = readAttribute(ref, kAXValueAttribute, incomplete);
    if (!label(name).length) name = readAttribute(ref, kAXPlaceholderValueAttribute, incomplete);
    return [name isKindOfClass:NSString.class] ? name : @"";
}

// Bound work on remote AX servers as well as output size. Keep actual AX references,
// never re-resolve a numeric ID by repeating a traversal of a changing window.
static NSDictionary *inspect(AgentComputer *computer, AXUIElementRef app, id root, pid_t pid, bool menuBar, bool selectorScan, CancelCheck cancelled, const void *context) {
    computer.inspection = nil;
    computer.controls = nil;
    NSMutableArray *queue = [NSMutableArray arrayWithObject:root];
    NSMutableSet *seen = [NSMutableSet setWithObject:root];
    NSMutableArray *controls = [NSMutableArray array];
    NSMutableArray *rows = [NSMutableArray array];
    CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 1.2;
    // Internal scans need uniqueness across the tree, not just the first page of rows.
    NSUInteger limit = selectorScan ? 512 : 192;
    NSUInteger cursor = 0;
    bool truncated = false;
    while (cursor < queue.count && (selectorScan || rows.count < 96) && CFAbsoluteTimeGetCurrent() < deadline) {
        if (cancelled(context)) return fail(@"computer call cancelled");
        id node = queue[cursor++];
        AXUIElementRef ref = element(node);
        if (!ref) continue;
        NSString *role = label(readAttribute(ref, kAXRoleAttribute, &truncated));
        NSArray *actions = actionNames(ref);
        bool pressable = [actions containsObject:(__bridge NSString *)kAXPressAction];
        // Some nodes (e.g. Calculator's AXSplitter) don't report actions. Keep
        // them in live scans so a potentially matching node can't be skipped.
        if (pressable || (selectorScan && !actions) || [@[@"AXTextField", @"AXTextArea", @"AXComboBox", @"AXSlider", @"AXCheckBox", @"AXRadioButton", @"AXPopUpButton", @"AXStaticText"] containsObject:role]) {
            NSString *fullName = controlName(ref, role, &truncated);
            NSString *name = label(fullName);
            NSMutableDictionary *row = [@{@"role": role, @"pressable": (pressable ? @YES : @NO), @"label": name} mutableCopy];
            if (fullName.length > 100) row[@"label_truncated"] = @YES;
            if (!actions) row[@"actions_unknown"] = @YES;
            id identifier = readAttribute(ref, kAXIdentifierAttribute, &truncated);
            if ([identifier isKindOfClass:NSString.class] && [identifier length] > 0 && [identifier length] <= 512) row[@"identifier"] = identifier;
            id enabled = attribute(ref, kAXEnabledAttribute);
            if ([enabled isKindOfClass:NSNumber.class]) row[@"enabled"] = @([enabled boolValue]);
            if ([role isEqualToString:@"AXCheckBox"] || [role isEqualToString:@"AXRadioButton"] || [role isEqualToString:@"AXSlider"]) {
                id value = attribute(ref, kAXValueAttribute);
                if ([value isKindOfClass:NSNumber.class] && isfinite([value doubleValue])) row[@"value"] = value;
            }
            if (pressable) {
                [controls addObject:node];
                row[@"control"] = @(controls.count);
            }
            [rows addObject:row];
        }
        CFArrayRef children = NULL;
        AXError error = AXUIElementCopyAttributeValues(ref, kAXChildrenAttribute, 0, limit, &children);
        if (error != kAXErrorSuccess) {
            // Calculator (and other AX servers) reject index zero for empty arrays.
            // Don't assume an invalid range is a leaf unless the server confirms it.
            CFIndex count = -1;
            if (error == kAXErrorIllegalArgument &&
                AXUIElementGetAttributeValueCount(ref, kAXChildrenAttribute, &count) == kAXErrorSuccess && count == 0) continue;
            if (error != kAXErrorAttributeUnsupported && error != kAXErrorNoValue) truncated = true;
            continue;
        }
        NSArray *list = CFBridgingRelease(children);
        if (list.count == limit) truncated = true;
        for (id child in list) {
            if (queue.count >= limit) { truncated = true; break; }
            if (element(child) && ![seen containsObject:child]) {
                [seen addObject:child];
                [queue addObject:child];
            }
        }
    }
    id title = attribute(element(root), kAXTitleAttribute);
    id current = menuBar ? attribute(app, kAXMenuBarAttribute) : focusedWindow(app);
    NSRunningApplication *front = NSWorkspace.sharedWorkspace.frontmostApplication;
    if (front.processIdentifier != pid || !sameElement(current, root)) return fail(@"foreground app or window changed during inspection");
    if (!selectorScan) {
        computer.inspectedWindow = root;
        computer.inspectedPID = pid;
        computer.menuBar = menuBar;
    }
    computer.inspection = NSUUID.UUID.UUIDString;
    computer.controls = controls;
    return @{@"inspection": computer.inspection, @"frontmost_app": appInfo(front),
             @"scope": menuBar ? @"menu_bar" : @"window", @"title": label(title),
             @"title_truncated": (([title isKindOfClass:NSString.class] && [title length] > 100) ? @YES : @NO),
             @"controls": rows, @"truncated": ((truncated || cursor < queue.count) ? @YES : @NO)};
}

static bool belongsToRoot(id target, id root) {
    for (int depth = 0; depth < 20; depth++) {
        if (sameElement(target, root)) return true;
        AXUIElementRef ref = element(target);
        if (!ref) return false;
        if (depth == 0 && sameElement(attribute(ref, kAXWindowAttribute), root)) return true;
        target = attribute(ref, kAXParentAttribute);
    }
    return false;
}

static CGPoint screenPoint(CGRect bounds, size_t width, size_t height, NSUInteger x, NSUInteger y) {
    return CGPointMake(CGRectGetMinX(bounds) + ((double)x + 0.5) * CGRectGetWidth(bounds) / width,
                       CGRectGetMinY(bounds) + ((double)y + 0.5) * CGRectGetHeight(bounds) / height);
}

static bool pointerEvents(NSDictionary *args, CGPoint point, CGPoint destination, pid_t pid,
                          CancelCheck cancelled, const void *context) {
    NSString *action = args[@"action"];
    if ([action isEqual:@"scroll"]) {
        CGEventRef event = CGEventCreateScrollWheelEvent(NULL, kCGScrollEventUnitPixel, 1, -[args[@"pixels"] intValue]);
        if (!event) return false;
        CGEventSetLocation(event, point);
        bool sent = frontPID() == pid && !cancelled(context);
        if (sent) CGEventPost(kCGHIDEventTap, event);
        CFRelease(event);
        return sent;
    }
    bool drag = [action isEqual:@"drag"];
    bool right = !drag && [args[@"right_button"] isEqual:@YES];
    CGMouseButton button = right ? kCGMouseButtonRight : kCGMouseButtonLeft;
    CGEventRef down = CGEventCreateMouseEvent(NULL, right ? kCGEventRightMouseDown : kCGEventLeftMouseDown, point, button);
    CGEventRef up = CGEventCreateMouseEvent(NULL, right ? kCGEventRightMouseUp : kCGEventLeftMouseUp, point, button);
    CGEventRef move = drag ? CGEventCreateMouseEvent(NULL, kCGEventLeftMouseDragged, point, button) : NULL;
    bool sent = down && up && (!drag || move) && frontPID() == pid && !cancelled(context);
    if (sent && drag) {
        CGEventPost(kCGHIDEventTap, down);
        for (int i = 1; i <= 12 && !cancelled(context); i++) {
            double fraction = i / 12.0;
            point = CGPointMake(CGEventGetLocation(down).x + (destination.x - CGEventGetLocation(down).x) * fraction,
                                CGEventGetLocation(down).y + (destination.y - CGEventGetLocation(down).y) * fraction);
            CGEventSetLocation(move, point);
            CGEventPost(kCGHIDEventTap, move);
            [NSThread sleepForTimeInterval:0.012];
        }
        // Always release a button we pressed, even after barge-in.
        CGEventSetLocation(up, point);
        CGEventPost(kCGHIDEventTap, up);
        sent = !cancelled(context);
    } else if (sent) {
        int count = [args[@"click_count"] isEqual:@2] ? 2 : 1;
        for (int i = 1; i <= count; i++) {
            if (cancelled(context)) { sent = false; break; }
            CGEventSetIntegerValueField(down, kCGMouseEventClickState, i);
            CGEventSetIntegerValueField(up, kCGMouseEventClickState, i);
            CGEventPost(kCGHIDEventTap, down);
            CGEventPost(kCGHIDEventTap, up);
            if (i < count) [NSThread sleepForTimeInterval:0.05];
        }
    }
    if (down) CFRelease(down);
    if (up) CFRelease(up);
    if (move) CFRelease(move);
    return sent;
}

// Virtual key codes use the US keyboard positions. CGEvent Unicode input below
// is independent of the current keyboard layout and never touches the pasteboard.
static CGKeyCode keyCode(NSString *key) {
    static const CGKeyCode letters[] = {0,11,8,2,14,3,5,4,34,38,40,37,46,45,31,35,12,15,1,17,32,9,13,7,16,6};
    static const CGKeyCode numbers[] = {29,18,19,20,21,23,22,26,28,25};
    if (key.length == 1) {
        unichar ch = [key characterAtIndex:0];
        if (ch >= 'a' && ch <= 'z') return letters[ch - 'a'];
        if (ch >= '0' && ch <= '9') return numbers[ch - '0'];
    }
    NSNumber *code = (@{@"return": @36, @"escape": @53, @"tab": @48, @"space": @49, @"backspace": @51,
             @"delete": @117, @"left": @123, @"right": @124, @"down": @125, @"up": @126,
             @"home": @115, @"end": @119, @"pageup": @116, @"pagedown": @121})[key];
    return code ? code.unsignedShortValue : UINT16_MAX;
}

static bool keyEvents(pid_t pid, CGKeyCode code, CGEventFlags flags, NSString *text,
                      CancelCheck cancelled, const void *context) {
    CGEventRef down = CGEventCreateKeyboardEvent(NULL, code, true);
    CGEventRef up = CGEventCreateKeyboardEvent(NULL, code, false);
    bool ok = down && up;
    if (ok) {
        CGEventSetFlags(down, flags);
        CGEventSetFlags(up, flags);
        if (text) {
            UniChar chars[512];
            [text getCharacters:chars range:NSMakeRange(0, text.length)];
            CGEventKeyboardSetUnicodeString(down, text.length, chars);
            CGEventKeyboardSetUnicodeString(up, text.length, chars);
        }
        ok = frontPID() == pid && !cancelled(context);
        if (ok) {
            CGEventPost(kCGHIDEventTap, down);
            CGEventPost(kCGHIDEventTap, up);
        }
    }
    if (down) CFRelease(down);
    if (up) CFRelease(up);
    return ok;
}

static NSDictionary *run(AgentComputer *computer, NSDictionary *args, CancelCheck cancelled, const void *context) {
    if (cancelled(context)) return fail(@"computer call cancelled");
    NSString *action = args[@"action"];
    NSRunningApplication *front = NSWorkspace.sharedWorkspace.frontmostApplication;
    pid_t pid = front.processIdentifier;
    bool trusted = AXIsProcessTrusted();
    if ([action isEqualToString:@"status"]) {
        return @{@"frontmost_app": front ? appInfo(front) : NSNull.null,
                 @"accessibility": (trusted ? @YES : @NO), @"screen_recording": @(CGPreflightScreenCaptureAccess()),
                 @"event_posting": @(CGPreflightPostEventAccess()), @"built_in_display": ((builtInDisplay() != kCGNullDirectDisplay) ? @YES : @NO)};
    }
    if ([action isEqualToString:@"apps"]) {
        NSMutableArray *apps = [NSMutableArray array];
        for (NSRunningApplication *app in NSWorkspace.sharedWorkspace.runningApplications) {
            if (app.activationPolicy == NSApplicationActivationPolicyRegular && app.bundleIdentifier) [apps addObject:appInfo(app)];
        }
        return @{@"apps": apps, @"frontmost_app": front ? appInfo(front) : NSNull.null};
    }
    if ([action isEqualToString:@"open_app"]) {
        clearSnapshots(computer);
        return openApp(args[@"bundle_id"], cancelled, context);
    }
    if ([action isEqual:@"visual_end"]) {
        computer.visualImage = nil;
        return @{};
    }
    if ([action hasPrefix:@"visual_"]) return visualObservation(computer, action, args, front, cancelled, context);
    if ([action isEqualToString:@"screenshot"]) return screenshot(computer, pid, [args[@"grid"] isEqual:@YES], cancelled, context);
    bool waitProbe = [action isEqualToString:@"wait_probe"];
    if (waitProbe) {
        clearInspection(computer);
        if (![front.bundleIdentifier isEqual:args[@"bundle_id"]]) {
            return @{@"frontmost_app": front ? appInfo(front) : NSNull.null, @"reason": @"different_foreground_app"};
        }
    }
    if (!trusted) return fail(@"Accessibility permission is required; enable it in System Settings → Privacy & Security, then restart the terminal if prompted");
    if ([action isEqual:@"click"] || [action isEqual:@"scroll"] || [action isEqual:@"drag"]) {
        bool sameScope = pid > 0 && computer.framePID == pid && builtInDisplay() == computer.display
            && CGRectEqualToRect(CGDisplayBounds(computer.display), computer.displayBounds);
        NSUInteger x = [args[@"x"] unsignedIntegerValue], y = [args[@"y"] unsignedIntegerValue];
        NSUInteger toX = [args[@"to_x"] unsignedIntegerValue], toY = [args[@"to_y"] unsignedIntegerValue];
        if (!sameScope) clearFrame(computer);
        if (!matchesToken(args[@"frame"], computer.frame)) return fail(@"stale frame, foreground app or display changed; take a new screenshot");
        if (x >= computer.width || y >= computer.height || ([action isEqual:@"drag"] && (toX >= computer.width || toY >= computer.height))) return fail(@"point falls outside the screenshot");
        if (!CGPreflightPostEventAccess()) return fail(@"macOS has not granted permission to post input events (check Accessibility settings)");
        CGPoint point = screenPoint(computer.displayBounds, computer.width, computer.height, x, y);
        CGPoint destination = screenPoint(computer.displayBounds, computer.width, computer.height, toX, toY);
        clearInspection(computer);
        // Consecutive single left clicks can share the coordinate map (e.g. select,
        // then place). Other gestures can open menus, scroll or rearrange the UI.
        bool reusable = [action isEqual:@"click"] && ![args[@"right_button"] isEqual:@YES]
            && ![args[@"click_count"] isEqual:@2];
        if (!reusable) clearFrame(computer);
        if (!pointerEvents(args, point, destination, pid, cancelled, context)) {
            clearFrame(computer);
            return fail(@"pointer action interrupted or foreground changed; observe before retrying");
        }
        return @{@"action": action, @"dispatched": @YES};
    }
    if (pid <= 0) return fail(@"No foreground application");
    id appObject = CFBridgingRelease(AXUIElementCreateApplication(pid));
    AXUIElementRef app = element(appObject);
    if (app) AXUIElementSetMessagingTimeout(app, 0.3f);
    id window = app ? focusedWindow(app) : nil;
    if (waitProbe) {
        if (!window) return @{@"frontmost_app": appInfo(front), @"reason": @"no_accessible_focused_window"};
        return inspect(computer, app, window, pid, false, false, cancelled, context);
    }
    if ([action isEqualToString:@"inspect"]) {
        bool menu = [args[@"menu_bar"] isEqual:@YES];
        id root = menu ? attribute(app, kAXMenuBarAttribute) : window;
        if (!element(root)) return fail(@"No accessible window or menu bar in the foreground; try a screenshot or inspect the menu bar");
        bool selectorScan = [args[@"selector_scan"] boolValue];
        if (selectorScan && (![front.bundleIdentifier isEqual:args[@"bundle_id"]] || pid != computer.inspectedPID
            || menu != computer.menuBar || !sameElement(root, computer.inspectedWindow))) {
            return fail(@"foreground app, window or menu bar differs from observation; inspect again");
        }
        return inspect(computer, app, root, pid, menu, selectorScan, cancelled, context);
    }
    if ([action isEqualToString:@"press"]) {
        id root = computer.menuBar ? attribute(app, kAXMenuBarAttribute) : window;
        NSUInteger index = [args[@"control"] unsignedIntegerValue];
        bool valid = matchesToken(args[@"inspection"], computer.inspection) && computer.inspectedPID == pid
            && sameElement(root, computer.inspectedWindow) && index > 0 && index <= computer.controls.count;
        id control = valid ? computer.controls[index - 1] : nil;
        bool menu = computer.menuBar;
        clearSnapshots(computer);
        if (!control) return fail(@"control numbers expire after input; use press with bundle_id and the exact label from inspect (omit control and inspection), or inspect for a fresh number");
        AXUIElementRef ref = element(control);
        id enabled = attribute(ref, kAXEnabledAttribute);
        if (args[@"identifier"] && ![attribute(ref, kAXIdentifierAttribute) isEqual:args[@"identifier"]]) return fail(@"control identifier changed before press");
        bool incomplete = false;
        if (args[@"role"] && (![attribute(ref, kAXRoleAttribute) isEqual:args[@"role"]] ||
            ![controlName(ref, args[@"role"], &incomplete) isEqual:args[@"label"]] || incomplete)) return fail(@"control role or label changed before press");
        if (!belongsToRoot(control, root) || ([enabled isKindOfClass:NSNumber.class] && ![enabled boolValue])) return fail(@"control is no longer available");
        id current = menu ? attribute(app, kAXMenuBarAttribute) : focusedWindow(app);
        if (!sameElement(current, root) || frontPID() != pid || cancelled(context)) return fail(@"focus changed or call cancelled before press");
        AXError error = AXUIElementPerformAction(ref, kAXPressAction);
        if (error != kAXErrorSuccess) return fail([NSString stringWithFormat:@"Accessibility press did not confirm success (error %d); inspect before retrying", error]);
    } else {
        clearInspection(computer);
        if (![front.bundleIdentifier isEqual:args[@"bundle_id"]]) return fail(@"Foreground application differs from bundle_id; check status");
        if ([action isEqualToString:@"type"]) {
            id focus = attribute(app, kAXFocusedUIElementAttribute);
            AXUIElementRef ref = element(focus);
            if (!ref || [attribute(ref, kAXSubroleAttribute) isEqual:@"AXSecureTextField"]) {
                return fail(@"no focused input element in the target window, or the element is a secure text field");
            }
            Boolean settable = false;
            AXError capability = AXUIElementIsAttributeSettable(ref, kAXSelectedTextAttribute, &settable);
            if (!sameElement(attribute(app, kAXFocusedUIElementAttribute), focus) || (window && !sameElement(focusedWindow(app), window)) || frontPID() != pid || cancelled(context)) {
                return fail(@"focus changed or call cancelled before typing");
            }
            if (capability == kAXErrorSuccess && settable) {
                AXError error = AXUIElementSetAttributeValue(ref, kAXSelectedTextAttribute, (__bridge CFStringRef)args[@"text"]);
                if (error == kAXErrorSuccess) return @{@"action": action, @"dispatched": @YES, @"method": @"accessibility"};
                if (error != kAXErrorAttributeUnsupported && error != kAXErrorNotImplemented) {
                    return fail([NSString stringWithFormat:@"Accessibility did not confirm text insertion (error %d); verify before retrying", error]);
                }
            }
            if (!CGPreflightPostEventAccess()) return fail(@"macOS has not granted permission to post input events (check Accessibility settings)");
            if (!sameElement(attribute(app, kAXFocusedUIElementAttribute), focus) || !keyEvents(pid, 0, 0, args[@"text"], cancelled, context)) {
                return fail(@"could not post text; focus changed or call was cancelled");
            }
        } else if ([action isEqualToString:@"key"]) {
            if (!CGPreflightPostEventAccess()) return fail(@"macOS has not granted permission to post input events (check Accessibility settings)");
            if (window && !sameElement(focusedWindow(app), window)) return fail(@"focused window changed before keyboard input");
            CGKeyCode code = keyCode(args[@"key"]);
            CGEventFlags flags = 0;
            NSArray *modifiers = [args[@"modifiers"] isKindOfClass:NSArray.class] ? args[@"modifiers"] : @[];
            if ([modifiers containsObject:@"cmd"]) flags |= kCGEventFlagMaskCommand;
            if ([modifiers containsObject:@"shift"]) flags |= kCGEventFlagMaskShift;
            if ([modifiers containsObject:@"alt"]) flags |= kCGEventFlagMaskAlternate;
            if ([modifiers containsObject:@"ctrl"]) flags |= kCGEventFlagMaskControl;
            if (code == UINT16_MAX || !keyEvents(pid, code, flags, nil, cancelled, context)) return fail(@"could not post key; app changed or call was cancelled");
        } else {
            return fail(@"unknown computer action");
        }
    }
    return @{@"action": action, @"dispatched": @YES};
}

void agent_computer_pump_main_loop(void) {
    @autoreleasepool {
        (void)NSWorkspace.sharedWorkspace;
        // Give the loop a source even before AppKit has subscribed to any events.
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:0.04];
        [NSRunLoop.mainRunLoop runUntilDate:deadline];
    }
}

// Only this small C ABI crosses into Rust. The synchronous dispatcher borrows the
// cancellation context; asynchronous capture callbacks never use it.
void *agent_computer_create(void) {
    @autoreleasepool {
        AgentComputer *computer = [AgentComputer new];
        return (__bridge_retained void *)computer;
    }
}

void agent_computer_destroy(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}

char *agent_computer_execute(void *handle, const char *json, CancelCheck cancelled, const void *context) {
    @autoreleasepool {
        AgentComputer *computer = (__bridge AgentComputer *)handle;
        NSData *input = [NSData dataWithBytes:json length:strlen(json)];
        NSDictionary *args = [NSJSONSerialization JSONObjectWithData:input options:0 error:NULL];
        NSDictionary *result = run(computer, args, cancelled, context);
        NSData *encoded = [NSJSONSerialization dataWithJSONObject:result options:0 error:NULL];
        NSString *string = encoded ? [[NSString alloc] initWithData:encoded encoding:NSUTF8StringEncoding] : @"{\"error\":\"cannot encode computer result\"}";
        return strdup(string.UTF8String);
    }
}
